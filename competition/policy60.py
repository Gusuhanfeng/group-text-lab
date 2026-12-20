def plan60(elapsed):
    # Leave 2000s after GLM for pair review, then 1200s before 9h.
    remaining=29200-elapsed
    tokens=184000 if remaining>=7800 else 147200 if remaining>=6600 else 110400 if remaining>=5400 else 73600
    return tokens,29200,29700,30000,31200

def require60(report):
    if report.get('status')!='applied':
        raise RuntimeError('GLM stage incomplete: '+str(report.get('reason',report.get('status')))[:160])
