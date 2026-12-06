"""Trainiert die finalen Themenmodelle und schreibt Tabellen und Grafiken nach results/.

    python -m maengelmelder.analyze [--k 10]

- topics_nmf.csv, topics_lda.csv: Name, Anteil, Top-Wörter und Beispielmeldungen je Thema
- topic_keywords.csv: Top-Keywords je Thema mit Gewicht, für NMF und LDA
- topics_nmf.png, topics_lda.png: Themenübersicht mit Anteil und Top-Keywords
- crosstab_nmf.csv/.png: Verteilung der NMF-Themen je service_name
- subtopics.csv, subtopics_k.csv: Unterthemen je Kategorie (NMF) und die Kennzahlen zur Wahl ihres k
- results.xlsx: alle Tabellen zusätzlich als Blätter einer Excel-Datei
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from maengelmelder.export import ResultWriter
from maengelmelder.labels import LDA_LABELS, NMF_LABELS, SUBTOPIC_LABELS, TopicLabels
from maengelmelder.select_k import KSelection
from maengelmelder.topics import FittedTopics, TopicEvaluator, lda_spec, nmf_spec
from maengelmelder.vectorize import CorpusVectorizer


SERIES_COLOR = "#257de0"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"


def topic_table(topics: FittedTopics, descriptions: pd.Series, labels: TopicLabels, n_terms: int = 10,
                n_examples: int = 2) -> pd.DataFrame:
    dominant = topics.dominant_topic()
    rows = []
    for topic, terms in enumerate(topics.top_terms(n_terms)):
        strongest = np.argsort(topics.doc_topics[:, topic])[::-1][:n_examples]
        rows.append({
            "Thema": topic,
            "Name": labels.name(topic, terms),
            "Anteil": round(float((dominant == topic).mean()), 3),
            "Meldungen": int((dominant == topic).sum()),
            "Top-Wörter": " ".join(terms),
            "Beispiele": " | ".join(_shorten(descriptions.iloc[i]) for i in strongest),
        })
    return pd.DataFrame(rows).sort_values("Anteil", ascending=False)


def _shorten(text: str, length: int = 140) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= length else text[: length - 1] + "…"


def keyword_table(topics: FittedTopics, labels: TopicLabels, n_terms: int = 10) -> pd.DataFrame:
    """Eine Zeile je Thema und Keyword, Themen absteigend nach Anteil."""
    dominant = topics.dominant_topic()
    rows = []
    for topic, weighted in enumerate(topics.top_weights(n_terms)):
        name = labels.name(topic, [term for term, _ in weighted])
        share = round(float((dominant == topic).mean()), 3)
        for rank, (term, weight) in enumerate(weighted, start=1):
            rows.append({"Thema": topic, "Name": name, "Anteil": share, "Rang": rank,
                         "Keyword": term, "Gewicht": round(weight, 4)})
    return pd.DataFrame(rows).sort_values(["Anteil", "Thema", "Rang"], ascending=[False, True, True])


def plot_topic_overview(keywords: pd.DataFrame, title: str, path: Path, n_terms: int = 8, columns: int = 2) -> None:
    """Ein Feld je Thema: Name und Anteil als Überschrift, darunter die Top-Keywords nach Gewicht."""
    topics = list(dict.fromkeys(keywords["Thema"]))
    rows = -(-len(topics) // columns)
    shown = keywords[keywords["Rang"] <= n_terms]
    fig, axes = plt.subplots(rows, columns, figsize=(4.6 * columns, 2.1 * rows), sharex=True, squeeze=False)
    for ax, topic in zip(axes.flat, topics):
        terms = shown[shown["Thema"] == topic]
        ax.barh(terms["Keyword"], terms["Gewicht"], color=SERIES_COLOR, height=0.6)
        ax.invert_yaxis()
        share = f"{terms['Anteil'].iloc[0] * 100:.1f}".replace(".", ",")
        ax.set_title(f"{terms['Name'].iloc[0]} · {share} %",
                     loc="left", fontsize=9, color=TEXT_PRIMARY)
        ax.tick_params(axis="y", labelsize=8, length=0, colors=TEXT_PRIMARY)
        ax.tick_params(axis="x", labelsize=7, colors=TEXT_SECONDARY)
        ax.grid(axis="x", color="#e5e5e5", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
    for ax in axes.flat[len(topics):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Gewicht im Thema", fontsize=8, color=TEXT_SECONDARY)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT_PRIMARY)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_crosstab(crosstab: pd.DataFrame, labels: list[str], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(1.1 * crosstab.shape[1] + 4, 0.5 * crosstab.shape[0] + 1.5))
    ax.imshow(crosstab.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (row, col), value in np.ndenumerate(crosstab.values):
        if value >= 0.05:
            ax.text(col, row, f"{value:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if value > 0.5 else "#1a1a1a")
    ax.set_xticks(range(crosstab.shape[1]), labels, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(crosstab.shape[0]), crosstab.index, fontsize=8)
    ax.set_title("NMF-Themen je Kategorie (Zeilenanteile)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


class SubtopicAnalysis:
    """Modelliert jede Kategorie einzeln, um Sammelthemen aufzuschlüsseln.

    k wird je Kategorie wie bei den Hauptthemen gewählt: unter den k mit
    Stabilität >= min_stability das mit der höchsten Kohärenz c_v. Erreicht kein
    k die Schwelle, gilt das stabilste k, und die Kategorie wird als nicht stabil
    markiert. Sonst würde die Kohärenz ein zufälliges, großes k auswählen.
    """

    def __init__(self, labels: Mapping[str, TopicLabels] = SUBTOPIC_LABELS, k_range: range = range(2, 9),
                 min_docs: int = 500, min_stability: float = 0.75, runs: int = 3) -> None:
        self._labels = labels
        self._k_range = k_range
        self._min_docs = min_docs
        self._min_stability = min_stability
        self._runs = runs

    def run(self, corpus: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        subtopics, metrics = [], []
        for category, group in corpus.groupby("service_name"):
            if len(group) < self._min_docs:
                continue
            documents = group["tokens"].tolist()
            spec = nmf_spec(CorpusVectorizer(ngram_range=(1, 1)).tfidf(documents))
            evaluator = TopicEvaluator([d.split() for d in documents], [None] * len(documents))
            selection = KSelection(evaluator, len(documents), self._runs)

            scores = pd.DataFrame([selection.evaluate(spec, k) for k in self._k_range]).drop(columns="nmi")
            scores.insert(0, "Kategorie", category)
            k, is_stable = self._choose(scores)
            scores["gewählt"] = scores["k"] == k
            metrics.append(scores)

            labels = self._labels.get(category, TopicLabels({}))
            table = topic_table(spec.fit(k, seed=0), group["description"], labels, n_terms=8, n_examples=1)
            table.insert(0, "Kategorie", category)
            table.insert(1, "stabil", is_stable)
            subtopics.append(table)
        return pd.concat(subtopics, ignore_index=True), pd.concat(metrics, ignore_index=True)

    def _choose(self, scores: pd.DataFrame) -> tuple[int, bool]:
        stable = scores[scores["stability"] >= self._min_stability]
        if stable.empty:
            return int(scores.loc[scores["stability"].idxmax(), "k"]), False
        return int(stable.loc[stable["c_v"].idxmax(), "k"]), True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clean", type=Path, default=Path("data/processed/requests_clean.csv"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    writer = ResultWriter(args.out)

    corpus = pd.read_csv(args.clean)
    documents = corpus["tokens"].tolist()
    vectorizer = CorpusVectorizer(ngram_range=(1, 1))
    nmf = nmf_spec(vectorizer.tfidf(documents)).fit(args.k, seed=0)
    lda = lda_spec(vectorizer.bag_of_words(documents)).fit(args.k, seed=0)

    keywords = []
    for name, topics, labels in [("nmf", nmf, NMF_LABELS), ("lda", lda, LDA_LABELS)]:
        table = topic_table(topics, corpus["description"], labels)
        writer.write(table, f"topics_{name}")
        print(f"\n{name.upper()} (k={args.k})\n" + table[["Thema", "Name", "Anteil", "Top-Wörter"]].to_string(index=False))

        model_keywords = keyword_table(topics, labels)
        plot_topic_overview(model_keywords, f"{name.upper()}, k = {args.k}: Anteil der Meldungen und Top-Keywords je Thema",
                            args.out / f"topics_{name}.png")
        keywords.append(model_keywords.assign(Modell=name.upper()))
    writer.write(pd.concat(keywords)[["Modell", "Thema", "Name", "Anteil", "Rang", "Keyword", "Gewicht"]], "topic_keywords")

    crosstab = pd.crosstab(corpus["service_name"], nmf.dominant_topic(), normalize="index")
    topic_names = [NMF_LABELS.name(t, terms) for t, terms in enumerate(nmf.top_terms(2))]
    crosstab.columns = topic_names
    writer.write(crosstab, "crosstab_nmf", index=True)
    plot_crosstab(crosstab, topic_names, args.out / "crosstab_nmf.png")

    subtopics, metrics = SubtopicAnalysis().run(corpus)
    writer.write(subtopics, "subtopics")
    writer.write(metrics, "subtopics_k")
    print("\nUnterthemen je Kategorie\n" + subtopics[["Kategorie", "Name", "Anteil", "Top-Wörter"]].to_string(index=False))


if __name__ == "__main__":
    main()
