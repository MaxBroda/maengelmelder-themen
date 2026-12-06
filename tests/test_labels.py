from maengelmelder.labels import TopicLabels


def test_name_matches_the_two_leading_terms():
    labels = TopicLabels({("laterne", "leuchten"): "Laterne flackert"})

    assert labels.name(5, ["laterne", "leuchten", "defekt"]) == "Laterne flackert"


def test_unknown_topic_keeps_its_number():
    labels = TopicLabels({("laterne", "leuchten"): "Laterne flackert"})

    assert labels.name(5, ["leuchten", "laterne"]) == "Thema 5"
