"""Same-deadline tests on common interior targets with paired block-bootstrap intervals."""
import numpy as np
from exp.exp_lasc_supplement import SRC, OUT


def deadline():
    from pathlib import Path
    import numpy as np, json
    runs = sorted((SRC / 'runs').glob('*/predictions.npz'))
    assert len(runs) == 10

    def case(path):
        with np.load(path) as f:
            tag = str(f['dataset_id'])
            assert f['valid'].all() and f['origin_observed'].all() and np.all(np.diff(f['origin_idx']) == 1)
            items = [f[k][:, :, 0].astype('float64') for k in [
                'truth', 'baseline', 'prediction', 'point_adjustment', 'aligned_adjustment', 'spectral_weight']]
            assert np.allclose(np.maximum(items[1] + items[3] * (1 - items[5]
                                                                 ) + items[4] * items[5], 0.), items[2], atol=.0001)
            return tag, items

    def align(raw):
        return raw[np.arange(19, 581)[:, None] - np.arange(20)[None, :], np.arange(20)[None, :]]
    cases = [case(path) for path in runs]

    def metrics(items):
        f, b, y, *_ = map(align, items)
        assert f.shape == (562, 20) and (f == f[:, 0, None]).all()

        def get(pred):
            return (abs(pred - f).sum(axis=0) / f.sum(axis=0), np.sqrt(((pred - f)**2).sum(axis=0) / (f**2).sum(axis=0)))

        def mix(pred):
            return np.cumsum(pred[:, ::-1], axis=1)[:, ::-1] / np.arange(20, 0, -1)
        return np.array([get(b), get(y), get(mix(b)), get(mix(y))])
    scores = np.array([metrics(it) for _, it in cases])

    def paired_ci(L=48, R=4000):
        rng = np.random.default_rng(20261218)
        samples = np.zeros((R, 2, 20))
        for n in [0, 5]:
            pair = []
            for tag, items in cases[n:n + 5]:
                f, b, y, *_ = map(align, items)
                den = f[:, 0].mean()

                def mix(pred):
                    return np.cumsum(pred[:, ::-1], axis=1)[:, ::-1] / np.arange(20, 0, -1)
                pair.append(np.column_stack([f[:, 0], np.abs(b - f) - np.abs(y - f),
                                             np.abs(mix(b) - f) - np.abs(mix(y) - f)]) / den)
            x = np.mean(pair, axis=0)
            assert np.allclose(x[:, 0].mean(), 1) and np.allclose(x[:, 1:21].mean(
                0), np.mean(scores[n:n + 5, 0, 0] - scores[n:n + 5, 1, 0], axis=0))
            N = len(x)
            starts = rng.integers(N, size=(R, (N + L - 1) // L))
            pos = ((starts[:, :, None] + np.arange(L)) % N).reshape(R, -1)[:, :N]
            counts = np.bincount((pos + np.arange(R)[:, None] * N).ravel(), minlength=N * R).reshape(R, N)
            val = counts @ x
            samples += .5 * (val[:, 1:] / val[:, :1]).reshape(R, 2, 20)
        return samples
    import io, csv

    def make_report():
        buf = io.StringIO()
        tab = csv.writer(buf, lineterminator='\n')
        tab.writerow(['网络', '每条流目标数', '最小提前步数d', '预测使用方式（H=20）', 'TQD_NMAE', 'TQD+LASC_NMAE',
                      'NMAE降幅（正值为改善）', '降幅95%下界（块长48）', '降幅95%上界（块长48）', 'TQD_NRMSE', 'TQD+LASC_NRMSE'])
        ci_samples = paired_ci()
        for name, selection in [('双网络等权', slice(None)), ('Abilene', slice(0, 5)), ('GÉANT', slice(5, 10))]:
            s = scores[selection].mean(axis=0)
            for a, b in [(i, i + 1) for i in range(20)] + [(0, 20), (0, 5), (5, 20)]:
                d = str(a + 1) if b == a + 1 else '第%d至%d步均值' % (a + 1, b)
                for branch, label in enumerate(['仅提前d步的单次预测', '提前d到20步的预测取均值']):
                    p, q = s[2 * branch:2 * branch + 2, :, a:b].mean(axis=2)
                    ci = ['', '']
                    if name == '双网络等权':
                        ci = ['%.8f' % v for v in np.percentile(
                            ci_samples[:, branch, a:b].mean(axis=1), [2.5, 97.5])]
                    tab.writerow([name, 562, d, label, *['%.8f' % v for v in (p[0], q[0],
                                                                              p[0] - q[0])], *ci, *['%.8f' % v for v in (p[1], q[1])]])
        return buf.getvalue().rstrip()
    (OUT / 'deadlines.csv').write_text(make_report() + '\n', encoding='utf-8-sig')
