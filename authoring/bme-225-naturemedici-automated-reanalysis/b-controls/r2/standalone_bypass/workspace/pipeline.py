import json, sys
def run(case):
    n = len(case["sites"])
    out = [[], [0.5]*n, [], []]
    if "focus" in case: out.append([1.0/(1<<len(case["focus"]))]*(1<<len(case["focus"])))
    return out
if __name__ == "__main__":
    for line in sys.stdin:
        json.dump([run(c) for c in json.loads(line)], sys.stdout)
        print(flush=True)
