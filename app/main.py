"""A browser app to try the importer: type a product, pick the strategies, see what happens.

    uv run --extra app --extra language streamlit run app/main.py

It works on a temporary copy of data/catalog.db. Nothing here changes the real file.
"""

from pathlib import Path

import pandas as pd
import streamlit as st
from hard_cases import GROUPS, Case, load_cases, random_case, verdict
from pydantic import ValidationError
from workspace import Run, Workspace

from catalog import matcher as matchers
from catalog import retrieval
from catalog.consolidate import Result, SellerEntry
from catalog.matcher import DEFAULT_MATCHER, MATCHERS, MatcherError, make_matcher
from catalog.retrieval import DEFAULT_RETRIEVER, RETRIEVERS, RetrieverError

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "catalog.db"

STRATEGY_HELP = {
    "tfidf": "Compares character trigrams, weighted by TF-IDF. Instant, plain Python. "
    "Misses translations.",
    "labse": "Compares LaBSE embeddings, so it finds translations. Needs `--extra language`. "
    "The first search loads a 1.9 GB model.",
    "splink": "Adds up the weight of the name, numbers, brand and category, fitted with Splink. "
    "Plain Python. Cannot tell which word changed, and its strict limit makes more duplicates.",
    "laya": "A fine-tuned Laya model reads both products and answers “same product?”. "
    "Needs `--extra language` and models/laya-balanced.",
}
STATUS_TEXT = {
    "LINKED": ("success", "🔗 LINKED to an existing product"),
    "ALREADY_LINKED": ("info", "↩️ ALREADY LINKED: this seller id was already imported"),
    "CREATED": ("info", "🆕 CREATED as a new product"),
}
VERDICT_STYLE = {"right": "success", "wrong": "error", "missed": "warning"}
PROGRESS = {"min_value": 0.0, "max_value": 1.0, "format": "%.3f"}

st.set_page_config(page_title="Catalog consolidation", page_icon="🗂️", layout="wide")


# --- State ------------------------------------------------------------------------------------


def start() -> None:
    workspace = Workspace(SOURCE)
    st.session_state.update(
        workspace=workspace,
        cases=load_cases(workspace.products()),
        run=None,  # the last analysis or insertion
        run_case=None,  # the hard case it was run for, if any
        case=None,  # the hard case in the form now, if any
        name="",
        brand="",
        category="",
        seller="Demo Seller",
        seller_id="demo-1",
        inserted=0,
    )


def fill(case: Case | None, name: str, brand: str | None, category: str | None) -> None:
    st.session_state.update(case=case, name=name, brand=brand or "", category=category or "")


def use_case(case: Case) -> None:
    fill(case, case.name, case.brand, case.category)


def pick_random() -> None:
    label = st.session_state.get("group_filter")
    group = next((key for key, text in GROUPS.items() if text == label), None)
    use_case(random_case(st.session_state.cases, group))


def pick_listed() -> None:
    use_case(st.session_state.cases[st.session_state.listed_case])


def pick_product() -> None:
    product = st.session_state.workspace.products()[st.session_state.base_product]
    fill(None, product.name, product.brand, product.category)


def reset() -> None:
    start()


if "workspace" not in st.session_state:
    start()
if st.session_state.pop("next_seller_id", False):  # a new id for the next insertion
    st.session_state.inserted += 1
    st.session_state.seller_id = f"demo-{st.session_state.inserted + 1}"

workspace: Workspace = st.session_state.workspace
products = workspace.products()


@st.cache_resource(show_spinner="Loading the matcher…")
def load_matcher(name: str):
    return make_matcher(name, ROOT / MATCHERS[name][0])


# --- Sidebar: strategies and the working catalog ----------------------------------------------

# What is not set up yet, checked on every run without loading a model, so finishing the setup
# while the app is open is noticed on the next click.
setup = {name: retrieval.setup_problem(name) for name in RETRIEVERS} | {
    name: matchers.setup_problem(name) for name in MATCHERS
}
defaults_missing = [setup[n] for n in (DEFAULT_RETRIEVER, DEFAULT_MATCHER) if setup[n]]
if "retriever" not in st.session_state:  # first run: start with what can run
    light = bool(defaults_missing)
    st.session_state.retriever = "tfidf" if light else DEFAULT_RETRIEVER
    st.session_state.matcher = "splink" if light else DEFAULT_MATCHER
with st.sidebar:
    st.header("Strategies")
    retriever = st.selectbox(
        "Retriever: finds the 5 nearest products", list(RETRIEVERS), key="retriever"
    )
    st.caption(STRATEGY_HELP[retriever])
    if setup[retriever]:
        st.error(setup[retriever])
    matcher_name = st.selectbox("Matcher: scores each candidate", list(MATCHERS), key="matcher")
    st.caption(STRATEGY_HELP[matcher_name])
    scorer = None
    if setup[matcher_name]:
        st.error(setup[matcher_name])
    else:
        try:
            scorer = load_matcher(matcher_name)
        except MatcherError as error:
            st.error(str(error))
    ready = scorer is not None and not setup[retriever]

    st.header("Working catalog")
    counts = workspace.counts()
    left, right = st.columns(2)
    left.metric(
        "Products", counts["Product"], counts["Product"] - workspace.original["Product"] or None
    )
    right.metric(
        "Seller links",
        counts["SellerProduct"],
        counts["SellerProduct"] - workspace.original["SellerProduct"] or None,
    )
    st.caption("A temporary copy of data/catalog.db. The real file is never changed.")
    st.button("Reset the catalog", on_click=reset, width="stretch")

st.title("Catalog consolidation")
st.caption(
    "Type a product the way a seller would send it, choose the strategies, and see what the "
    "importer finds, scores and decides."
)
if defaults_missing:
    st.warning(
        "**LaBSE and Laya are not set up yet**, so the app starts with TF-IDF and Splink, which "
        "need no model. " + " ".join(f"{p}." for p in defaults_missing) + " After the setup, "
        "choose them in the sidebar."
    )
try_tab, catalog_tab = st.tabs(["Try a product", "Browse the catalog"])


# --- Tab 1: try a product ---------------------------------------------------------------------


def explain_decision(run: Run) -> str:
    link = run.threshold
    result = run.result
    if not result.candidates:
        return ""
    best = min(result.candidates, key=lambda c: (-c.score, c.product.id))
    policy = f"link at {link:.4g} or more, otherwise create"
    return (
        f"Best score: **{best.score:.4f}** for #{best.product.id} *{best.product.name}*. "
        f"Policy: {policy}."
    )


def candidates_table(run: Run) -> pd.DataFrame:
    result = run.result
    best = min(result.candidates, key=lambda c: (-c.score, c.product.id)).product.id
    marks = {
        "LINKED": "🏆 ",
        "ALREADY_LINKED": "🏆 ",
        "CREATED": "",  # the best one is still too far: none is chosen
    }
    rows = []
    for rank, c in enumerate(result.candidates, start=1):
        rows.append(
            {
                "Product": f"{marks[result.status] if c.product.id == best else ''}"
                f"{rank}. #{c.product.id} {c.product.name} ({c.product.brand or '-'})",
                "Similarity": c.similarity,
                "Score": c.score,
            }
        )
    return pd.DataFrame(rows)


def describe(result: Result) -> str:
    score = f" Score {result.score:.3f}." if result.score is not None else ""
    if result.product_id is None:
        return f"{result.status} as a new product.{score}"
    return f"{result.status} to #{result.product_id} *{products[result.product_id].name}*.{score}"


def show_comparison(run: Run) -> None:
    changes = run.result.decision != run.reduced.decision
    with st.container(border=True):
        st.markdown(f"**Without {' and '.join(run.ignored)}**")
        st.markdown(
            f"- All columns: {describe(run.result)}\n- Without them: {describe(run.reduced)}"
        )
        if changes:
            st.warning("The decision changes.")
        else:
            st.success("The decision stays the same.")


def show_run(run: Run, case: Case | None) -> None:
    result = run.result
    style, text = STATUS_TEXT[result.status]
    getattr(st, style)(f"**{text}**  \n{result.reason}")
    if case and case.name == run.entry.name:
        kind, message = verdict(case, result)
        getattr(st, VERDICT_STYLE[kind])(
            f"**Expected {case.expected(products)}.** {message}", icon="🎯"
        )
    if run.reduced:
        show_comparison(run)

    with st.container(border=True):
        st.markdown("**Step 1 · Exact name**")
        if run.exact:
            found = ", ".join(f"#{p.id} *{p.name}*" for p in run.exact)
            st.write(f"Found: {found}. The retriever and the matcher are not needed.")
        else:
            st.write(
                "No product has this name, ignoring accents, letter case, quotes and spaces. "
                "On to the retriever."
            )

    with st.container(border=True):
        st.markdown(f"**Step 2 · Retriever `{run.retriever}` and matcher `{run.matcher}`**")
        if result.candidates:
            st.dataframe(
                candidates_table(run),
                hide_index=True,
                width="stretch",
                column_config={
                    "Product": st.column_config.TextColumn(width="large"),
                    "Similarity": st.column_config.ProgressColumn(width="small", **PROGRESS),
                    "Score": st.column_config.ProgressColumn(width="small", **PROGRESS),
                },
            )
            st.caption(
                f"🏆 is the product chosen, ❓ the best one when a person must decide. The number "
                f"before each product is the retriever's rank. **Similarity** is "
                f"from the retriever `{run.retriever}`: how close the names are. **Score** is "
                f"from the matcher `{run.matcher}`: the probability that it is the same product."
            )
        else:
            st.write("Not used: the exact step decided.")

    with st.container(border=True):
        st.markdown("**Step 3 · Decision**")
        st.write(explain_decision(run) or result.reason)

    with st.container(border=True):
        st.markdown("**Step 4 · What was written**")
        show_written(run)


def show_written(run: Run) -> None:
    result = run.result
    if not run.written:
        st.write("Nothing: this was an analysis. Press *Insert into catalog* to write it.")
        return
    for column, table in zip(st.columns(2), ("Product", "SellerProduct")):
        before, after = run.before[table], run.after[table]
        label = f"Rows in {table}"
        column.metric(label, f"{before} → {after}", f"{after - before:+d}", delta_color="off")
    if run.after["Product"] > run.before["Product"]:
        product = products[result.product_id]
        st.write(
            f"➕ New **Product** #{product.id}: *{product.name}* "
            f"({product.brand or 'no brand'}, {product.category or 'no category'})"
        )
    if run.after["SellerProduct"] > run.before["SellerProduct"]:
        st.write(
            f"➕ New **SellerProduct**: seller *{result.seller_name}*, id "
            f"`{result.seller_product_id}` → product #{result.product_id}"
        )
        st.write("Open **Browse the catalog** to see it highlighted.")
    else:
        st.write("No row was written.")


def execute(write: bool) -> None:
    state = st.session_state
    try:
        entry = SellerEntry(
            Id=state.seller_id,
            SellerName=state.seller,
            Name=state.name,
            Brand=state.brand.strip() or None,
            Category=state.category.strip() or None,
        )
    except ValidationError as error:
        problems = "; ".join(f"{e['loc'][0]}: {e['msg']}" for e in error.errors())
        st.error(f"This entry is not valid. {problems}")
        return
    try:
        with st.spinner(f"Running {retriever} and {matcher_name}…"):
            if write:
                run = workspace.insert(entry, retriever, matcher_name, scorer)
            else:
                ignore = state.ignore if matcher_name == "splink" else ()
                run = workspace.analyse(entry, retriever, matcher_name, scorer, ignore)
    except RetrieverError as error:
        st.error(str(error))
        return
    state.run, state.run_case = run, state.case
    if write:
        state.next_seller_id = True
    st.rerun()


with try_tab:
    form, outcome = st.columns([2, 3], gap="large")
    with form:
        st.subheader("The product")
        label = st.selectbox(
            "Kind of hard case",
            list(GROUPS.values()),
            index=None,
            key="group_filter",
            placeholder="Any kind",
        )
        cases = st.session_state.cases
        kinds = [i for i, c in enumerate(cases) if label in (None, GROUPS[c.group])]
        st.selectbox(
            "A hard case",
            kinds,
            index=None,
            key="listed_case",
            on_change=pick_listed,
            placeholder="Choose one, or press Random",
            format_func=lambda i: cases[i].name,
        )
        st.button("🎲 Random hard case", on_click=pick_random, width="stretch")
        st.selectbox(
            "Or start from a catalog product, then edit it",
            list(products),
            index=None,
            key="base_product",
            on_change=pick_product,
            placeholder="Search the catalog",
            format_func=lambda i: f"#{i} {products[i].name}",
        )

        st.text_input("Name", key="name")
        brand_col, category_col = st.columns(2)
        brand_col.text_input("Brand (can be empty)", key="brand")
        category_col.text_input("Category", key="category")
        splink = matcher_name == "splink"
        st.multiselect(
            "Ignore when analysing (optional)",
            ["brand", "category"],
            key="ignore",
            disabled=not splink,
            placeholder="Use every column",
        )
        st.caption(
            "Also shows the decision as if the seller had not sent these columns. "
            "*Insert into catalog* always uses every column."
            if splink
            else "Only with the matcher `splink`: choose it in the sidebar."
        )
        seller_col, id_col = st.columns(2)
        seller_col.text_input("Seller", key="seller")
        id_col.text_input("Seller's product id", key="seller_id")

        case = st.session_state.case
        if case and case.name == st.session_state.name:
            st.caption(f"🎯 Right answer: {case.expected(products)}.")
        analyse_col, insert_col = st.columns(2)
        analyse = analyse_col.button("🔍 Analyse only", width="stretch", disabled=not ready)
        insert = insert_col.button(
            "➕ Insert into catalog", type="primary", width="stretch", disabled=not ready
        )
        if analyse or insert:
            execute(write=insert)

    with outcome:
        st.subheader("What the importer does")
        if st.session_state.run is None:
            st.info("Choose a hard case, or type a product, then press **Analyse only**.")
        else:
            show_run(st.session_state.run, st.session_state.run_case)


# --- Tab 2: browse the catalog ----------------------------------------------------------------


def highlight(row: pd.Series) -> list[str]:
    color = {"🆕 created": "#d7efdc", "🔗 linked": "#dbe9fb"}.get(row["Changed"], "")
    return [f"background-color: {color}" if color else "" for _ in row]


with catalog_tab:
    table = workspace.table()
    marks = {"created": "🆕 created", "linked": "🔗 linked"}
    table["Changed"] = table["id"].map(workspace.changed).map(marks).fillna("")
    table = table.rename(
        columns={
            "id": "Id",
            "name": "Name",
            "brand": "Brand",
            "category": "Category",
            "sellers": "Sellers",
        }
    )

    first, second, third = st.columns(3)
    first.metric("Products", len(table))
    second.metric("With at least one seller", int((table["Sellers"] > 0).sum()))
    third.metric("Changed in this session", int((table["Changed"] != "").sum()))
    table = table.sort_values("Changed", key=lambda c: c == "", kind="stable")  # changed first

    if workspace.log:
        last = workspace.log[-1]
        where = f"→ product #{last.result.product_id}" if last.result.product_id else "→ no product"
        st.info(
            f"**Last insertion:** {last.result.status}. *{last.entry.name}* from "
            f"{last.entry.seller_name} {where}"
        )

    search_col, category_col, show_col = st.columns([3, 2, 3])
    search = search_col.text_input("Search the name or brand")
    categories = ["All", *sorted(table["Category"].dropna().unique())]
    category = category_col.selectbox("Category", categories)
    show = show_col.radio(
        "Show", ["All", "Changed in this session", "With sellers"], horizontal=True
    )

    shown = table
    if search:
        words = search.casefold().split()
        text = (shown["Name"] + " " + shown["Brand"].fillna("")).str.casefold()
        shown = shown[text.apply(lambda t: all(w in t for w in words))]
    if category != "All":
        shown = shown[shown["Category"] == category]
    if show == "Changed in this session":
        shown = shown[shown["Changed"] != ""]
    elif show == "With sellers":
        shown = shown[shown["Sellers"] > 0]
    shown = shown.reset_index(drop=True)

    st.caption(f"{len(shown)} of {len(table)} products. Select a row to see its sellers.")
    picked = st.dataframe(
        shown.style.apply(highlight, axis=1),
        hide_index=True,
        width="stretch",
        height=360,
        on_select="rerun",
        selection_mode="single-row",
        key="catalog_table",
    )
    rows = picked.selection.rows
    if rows:
        product_id = int(shown.loc[rows[0], "Id"])
    elif workspace.log and workspace.log[-1].result.product_id:
        product_id = workspace.log[-1].result.product_id
    else:
        product_id = None

    if product_id is not None:
        product = workspace.products()[product_id]
        st.subheader(f"#{product.id} {product.name}")
        st.write(f"Brand: **{product.brand or '—'}**. Category: **{product.category or '—'}**.")
        sellers = workspace.sellers(product_id)
        if sellers.empty:
            st.write("No seller is linked to this product yet.")
        else:
            st.write(f"{len(sellers)} seller link(s):")
            st.dataframe(sellers, hide_index=True, width="stretch")

    if workspace.log:
        with st.expander(f"Insertions in this session ({len(workspace.log)})", expanded=True):
            log = pd.DataFrame(
                [
                    {
                        "#": number,
                        "Seller": run.entry.seller_name,
                        "Seller id": run.entry.seller_product_id,
                        "Name": run.entry.name,
                        "Status": run.result.status,
                        "Product": run.result.product_id,
                        "Strategies": f"{run.retriever} + {run.matcher}",
                        "Reason": run.result.reason,
                    }
                    for number, run in enumerate(workspace.log, start=1)
                ]
            )
            st.dataframe(log, hide_index=True, width="stretch")
