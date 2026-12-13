"""Independent digital numeric-data check. Remote code is parsed, never executed."""
import ast
import csv
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from game_engine.models import load_data


def main():
    cards, nobles = load_data()
    noble_url = "https://raw.githubusercontent.com/cestpasphoto/alpha-zero-general/master/splendor/SplendorLogic.py"
    card_url = "https://raw.githubusercontent.com/anicolao/splendor/main/data/verified_card_properties.csv"
    source = urlopen(noble_url, timeout=30).read()
    tree = ast.parse(source)
    definitions = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == "all_nobles" for t in node.targets))
    assert sorted((tuple(n.requirements), n.points) for n in nobles) == sorted((tuple(n[:5]), n[6]) for n in definitions)
    raw_cards = urlopen(card_url, timeout=30).read()
    rows = list(csv.DictReader(io.StringIO(raw_cards.decode())))
    colors = ("white", "blue", "green", "red", "black")
    actual = sorted((c.tier, c.bonus, c.points, c.cost) for c in cards)
    reference = sorted((int(r["id"].split("-")[1][1:]), colors.index(r["id"].split("-")[0]),
                        int(r["prestige_points"]), tuple(int(r[k]) for k in colors)) for r in rows)
    assert actual == reference
    result = {"cards_matched": 90, "nobles_matched": 10, "physical_photo_audit": False,
              "method": "numeric set equality; independently maintained public digital transcriptions",
              "sources": [{"url": noble_url, "sha256": hashlib.sha256(source).hexdigest()},
                          {"url": card_url, "sha256": hashlib.sha256(raw_cards).hexdigest()}]}
    Path("docs/data_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
