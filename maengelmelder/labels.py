from __future__ import annotations

from collections.abc import Mapping, Sequence


class TopicLabels:
    """Benennt Themen anhand ihrer zwei stärksten Wörter.

    Die Namen sind die Lesart eines bestimmten Modelllaufs. Ein Thema, dessen
    Leitwörter keinem Namen entsprechen, behält seine Nummer. So bekommt ein
    Thema nach einem neuen Datenabruf nie einen Namen, der nicht mehr passt.
    """

    def __init__(self, names: Mapping[tuple[str, str], str]) -> None:
        self._names = dict(names)

    def name(self, topic: int, terms: Sequence[str]) -> str:
        return self._names.get(tuple(terms[:2]), f"Thema {topic}")


NMF_LABELS = TopicLabels({
    ("straße", "schlagloch"): "Straße und Verkehr",
    ("glasscherbe", "radweg"): "Glasscherben auf Rad- und Gehwegen",
    ("müll", "ablagern"): "Müll allgemein",
    ("fußweg", "grundstück"): "Bewuchs und blockierte Fußwege",
    ("abstellen", "sperrmüll"): "Abgestellter Sperrmüll",
    ("container", "leeren"): "Volle Wertstoff- und Altkleidercontainer",
    ("straßenlaterne", "defekt"): "Straßenlaterne defekt",
    ("illegal", "ablagerung"): "Illegale Ablagerung (Formelsprache)",
    ("gehweg", "entsorgung"): "Gehweg (gemischt)",
    ("laterne", "leuchten"): "Laterne flackert oder fällt aus",
})

LDA_LABELS = TopicLabels({
    ("müll", "mülleimer"): "Müll in Parks und an Haltestellen",
    ("müll", "gehweg"): "Sperrmüll auf Gehwegen",
    ("straße", "fußgänger"): "Verkehr und Verkehrssicherheit",
    ("laterne", "defekt"): "Defekte Beleuchtung",
    ("baum", "container"): "Gemischt: Bäume, Container, Fahrräder",
    ("radweg", "glasscherbe"): "Gemischt: Radwege, Scherben, Bewuchs",
    ("baustelle", "schild"): "Baustellen und Beschilderung",
    ("gehweg", "straße"): "Reinigung und Anliegerpflicht",
    ("fahrzeug", "parkplatz"): "Parken und abgestellte Fahrzeuge",
    ("illegal", "ablagerung"): "Gemischt: Ablagerungen und Plakate",
})

SUBTOPIC_LABELS: dict[str, TopicLabels] = {
    "Defekte Straßenlaterne": TopicLabels({
        ("laterne", "leuchten"): "Laterne flackert oder fällt aus",
        ("straßenlaterne", "defekt"): "Einzelne Straßenlaterne defekt",
        ("straßenbeleuchtung", "ausfallen"): "Beleuchtung großflächig ausgefallen",
    }),
    "Fahrzeugwrack": TopicLabels({
        ("kennzeichen", "fahrzeug"): "Abgemeldete Autos",
        ("fahrrad", "anschließen"): "Herrenlose Fahrräder",
    }),
    "Illegale Müllablagerung": TopicLabels({
        ("gehweg", "müll"): "Müll und Sperrmüll auf dem Gehweg",
        ("illegal", "ablagerung"): "Illegale Ablagerung (Formelsprache)",
    }),
    "Sonstiges": TopicLabels({
        ("gehweg", "straße"): "Gehwege und Straßen allgemein",
        ("kreuzung", "bordstein"): "Bordsteine, Ampeln und Kreuzungen",
        ("hängen", "wahlplakat"): "Wahlplakate",
        ("schlagloch", "tief"): "Schlaglöcher",
    }),
    "Vandalismus": TopicLabels({
        ("schild", "straße"): "Fehlende oder beschädigte Schilder",
        ("beschmiert", "beklebt"): "Beschmierte Verkehrszeichen",
    }),
    "Verschmutzte Grundstücke": TopicLabels({
        ("müll", "spielplatz"): "Müll auf Spielplätzen und Grünflächen",
        ("grundstück", "fußweg"): "Bewuchs und Anliegerpflicht",
    }),
    "Verschmutzte Straßen": TopicLabels({
        ("gehweg", "straße"): "Verschmutzung, Laub und Anliegerpflicht",
        ("glasscherbe", "radweg"): "Glasscherben auf Radwegen",
    }),
    "Verschmutzte Wertstoffcontainerplätze": TopicLabels({
        ("altkleidercontainer", "glascontainer"): "Nebenablagerungen an Containern",
        ("container", "pappe"): "Volle Container",
        ("müll", "entsorgen"): "Müll am Stellplatz",
    }),
    "Überfüllter Papierkorb": TopicLabels({
        ("papierkorb", "müll"): "Volle Papierkörbe an Haltestellen",
        ("mülleimer", "spielplatz"): "Volle Mülleimer in Parks und auf Spielplätzen",
    }),
}
