#!/bin/bash
# run.sh NAME 'json-config' : train, screen, bench
set -e; cd /home/user/w/night
python3 train.py "$(python3 -c "import json,sys;d=json.loads(sys.argv[2]);d['name']=sys.argv[1];print(json.dumps(d))" "$1" "$2")" > logs/$1.train.log 2>&1
python3 evalbase.py /home/user/w/weights/$1.pt > logs/$1.screen.log 2>&1
python3 bench.py analytic_rf.py --feats /home/user/w/feats/$1.pt > logs/$1.bench.log 2>&1
echo "$1 $(cat logs/$1.screen.log) | rf60: $(grep '"lesson": 60' logs/$1.bench.log | sed 's/.*"acc": \([0-9.]*\).*/\1/' | tr '\n' ' ')" >> logs/summary.txt
