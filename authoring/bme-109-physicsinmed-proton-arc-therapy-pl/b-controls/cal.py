import fields,score,strong
for i in range(12):
    c=fields.phantom(i)
    print(i,score.evaluate(c,strong.plan(c)),flush=True)
