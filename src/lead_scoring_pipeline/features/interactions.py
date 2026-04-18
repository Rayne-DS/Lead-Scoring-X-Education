import pandas as pd

def score_interactions_by_conversion_lift(df, cols, target='Converted', min_count=50):
    """
    Scores pairwise interactions by how much their best segment deviates from overall conversion.

    Returns a ranked DataFrame of interaction strength.
    """

    results = []
    base_rate = df[target].mean()

    for i in range(len(cols)):
        for j in range(i+1, len(cols)):
            c1, c2 = cols[i], cols[j]
            name = f"{c1}__X__{c2}"

            temp = df[[c1, c2, target]].copy()
            temp['interaction'] = temp[c1].astype(str) + " | " + temp[c2].astype(str)

            grp = temp.groupby('interaction')[target].agg(['mean', 'count'])
            grp = grp[grp['count'] >= min_count]

            if len(grp) == 0:
                continue

            max_lift = (grp['mean'] - base_rate).abs().max()

            results.append({
                'interaction': name,
                'max_lift': max_lift,
                'num_segments': len(grp)
            })

    return pd.DataFrame(results).sort_values('max_lift', ascending=False)
