from pathlib import Path
p=Path('environment/families.py')
s=p.read_text().replace('        original =', '''        if not isinstance(umi_dict, dict):
            raise TypeError("a dictionary of families is required")
        original =''').replace('            if not items or','''            if not isinstance(umi, tuple) or len(umi) != 2:
                raise ValueError("expected a (tag, UMI) pair")
            if not isinstance(items, list) or not items or''')
p.write_text(s)
Path('tests/fixed_modules/families.py').write_text(s)
p=Path('tests/grade.py')
s=p.read_text()
i=s.index('        # Each batch is sent')
s=s[:i]+'''        # Split a gene across nonadjacent epochs. Exercise missing catalog
        # genes, skipped epochs, partial overlap and repeated construction.
        try:
            tags, reads, truth = p_h1
            extra = (12, *reads[1][1:])
            waves = [reads[:2], [extra], reads[2:3], reads[3:]]
            target = truth[:2] + [(12, *truth[1][1:])] + truth[2:]
            catalog = {999: ((*truth[0][1:], 2),)}
            runs = [run_panel(tags, catalog=catalog, waves=waves) for _ in range(2)]
            for output in runs:
                metrics.score_panel(tags, sum(waves, []), target, output)
            record_case("stream_restart", "structural_invariants",
                        sorted(runs[0]) == sorted(runs[1]), "repeat four epochs")
        except Exception as e:
            record_case("stream_restart", "structural_invariants", False, str(e))

'''+s[i:]
p.write_text(s)
