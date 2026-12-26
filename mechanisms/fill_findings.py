import subprocess, json, re
s = open("FINDINGS.md").read()
tab = subprocess.run(["python3", "summarize.py"], capture_output=True, text=True).stdout.strip()
s = re.sub(r"(<!-- SEEDS -->.*?<!-- /SEEDS -->|SEED_TABLES_PLACEHOLDER)", lambda m: "<!-- SEEDS -->\n" + tab + "\n<!-- /SEEDS -->", s, flags=re.S)
rows = []
for sp in ("val", "test"):
    try:
        for r in json.load(open(f"results/feats_d30kmlp_{sp}.json")):
            rows.append(f"| {r['lesson']} ({sp} rows) | {r['ridge']} | {r['gauss16']} | {r['gauss16+experts']} | {r['fused']} |")
    except FileNotFoundError: pass
s = re.sub(r"(<!-- BASE -->.*?<!-- /BASE -->|BASE_TABLE_PLACEHOLDER)", lambda m: "<!-- BASE -->\n" + "\n".join(rows) + "\n<!-- /BASE -->", s, flags=re.S)
open("FINDINGS.md", "w").write(s)
