"""Figures and plain-language explanations for every step of burn_core.BurnEnsemble.analyze().

Shared by app.py and demo_pipeline.ipynb so both show exactly the same thing.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from PIL import Image

from burn_core import DEGREES, GRID, PATCH, SIZE, SHOW_BLOCKS, N_TAIL

# palette (dataviz reference instance, light mode)
TEXT, TEXT2, GRIDC, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
MEMBER = ["#257de0", "#f47230", "#00b894"]          # categorical slots 1-3: the three models
ENSEMBLE = "#191919"
DEGREE = ["#84b9f3", "#2370cd", "#0e3d7e"]         # ordinal blue ramp: degree 1 < 2 < 3
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f29a9a", "#c8302f"])
RGB = ["#ec4647", "#008a17", "#257de0"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRIDC, "axes.labelcolor": TEXT2,
    "axes.titlecolor": TEXT, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.labelsize": 8, "ytick.labelsize": 8, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.6,
    "legend.frameon": False, "axes.axisbelow": True, "legend.fontsize": 8, "font.size": 9, "figure.dpi": 110,
})


def _img_axes(ax, title=None):
    ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title)


def _overlay(ax, a, m, cmap, norm, strength, title=None, max_alpha=0.85):
    """Map on top of the photo; opacity grows with strength (0..1), so weak areas leave the photo visible."""
    from matplotlib.cm import ScalarMappable
    ax.imshow(a["resized"])
    rgba = cmap(norm(m))
    rgba[..., 3] = np.clip(strength, 0, 1) * max_alpha
    ax.imshow(rgba, extent=(0, SIZE, SIZE, 0), interpolation="bilinear")
    _img_axes(ax, title)
    return ScalarMappable(norm=norm, cmap=cmap)


def _bars(ax, values, colors, labels, width=0.8, offset=0.0, fmt="{:.2f}", show=True):
    x = np.arange(len(values)) + offset
    bars = ax.bar(x, values, width=width, color=colors, edgecolor=SURFACE, linewidth=2, label=labels)
    if show:
        for xi, v in zip(x, values):
            ax.text(xi, v + (0.01 if v >= 0 else -0.01) * max(1, abs(ax.get_ylim()[1])), fmt.format(v),
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=7, color=TEXT)
    return bars


def open_ref(path, size=None):
    """A labelled reference photo, or a grey placeholder when data/ was not downloaded (see README)."""
    try:
        im = Image.open(path).convert("RGB")
    except OSError:
        from PIL import ImageDraw
        im = Image.new("RGB", (320, 320), "#d9d9d9")
        ImageDraw.Draw(im).text((20, 150), "photo not downloaded (data/)", fill="#555555")
    return im.resize((size, size)) if size else im


# ---------------- figures ----------------
def fig_input(a):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw=dict(width_ratios=[1, 1, 1.3]))
    ax[0].imshow(a["resized"])
    _img_axes(ax[0], f"Загружено: {a['original_size'][0]}×{a['original_size'][1]} px")
    ax[1].imshow(a["resized"])
    _img_axes(ax[1], f"Сжато до {SIZE}×{SIZE} (без обрезки)")
    x = a["x"]
    for c, (name, col) in enumerate(zip("RGB", RGB)):
        ax[2].hist(x[c].ravel(), bins=64, range=(-1, 1), histtype="step", lw=2, color=col, label=f"{name}: среднее {x[c].mean():+.2f}")
    ax[2].set_title("Пиксели после перевода в [−1, 1]")
    ax[2].set_xlabel("значение = пиксель / 127.5 − 1")
    ax[2].set_ylabel("число пикселей")
    ax[2].legend()
    fig.tight_layout()
    return fig


def fig_patches(a, show=3):
    contrib = a["contrib_ens"][a["decision"]["argmax"]].ravel()
    picks = list(np.argsort(-contrib)[:show])
    fig = plt.figure(figsize=(11, 3.8))
    gs = fig.add_gridspec(show, 3, width_ratios=[1.4, 0.45, 2.2])
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(a["resized"])
    for k in range(GRID + 1):
        ax.axhline(k * PATCH - 0.5, color="white", lw=0.35, alpha=0.8)
        ax.axvline(k * PATCH - 0.5, color="white", lw=0.35, alpha=0.8)
    for j, i in enumerate(picks):
        r, c = divmod(int(i), GRID)
        ax.add_patch(plt.Rectangle((c * PATCH - 0.5, r * PATCH - 0.5), PATCH, PATCH, fill=False, ec=MEMBER[1], lw=2))
        ax.text(c * PATCH + PATCH + 2, r * PATCH + 7, str(j + 1), color="white", fontsize=8, weight="bold")
    _img_axes(ax, f"Сетка {GRID}×{GRID} = {GRID * GRID} патчей по {PATCH}×{PATCH} px")
    for j, i in enumerate(picks):
        r, c = divmod(int(i), GRID)
        axp = fig.add_subplot(gs[j, 1])
        axp.imshow(a["resized"][r * PATCH:(r + 1) * PATCH, c * PATCH:(c + 1) * PATCH], interpolation="nearest")
        _img_axes(axp)
        axp.set_title(f"патч {j + 1}: ряд {r + 1}, столбец {c + 1}", fontsize=7, weight="normal")
        axv = fig.add_subplot(gs[j, 2])
        v = a["patches"][int(i)]
        for ch, col in enumerate(RGB):
            axv.plot(np.arange(196) + 196 * ch, v[ch * 196:(ch + 1) * 196], color=col, lw=0.8)
        axv.set_xlim(0, 588), axv.set_ylim(-1.05, 1.05)
        axv.set_yticks([-1, 0, 1])
        if j == 0:
            axv.set_title("тот же патч как вектор из 588 чисел (196 R, 196 G, 196 B)", fontsize=8)
        if j < show - 1:
            axv.set_xticklabels([])
    fig.tight_layout()
    return fig


def _pca_rgb(tok):
    """3 main directions of the patch vectors -> R, G, B. Patches of one colour look alike to the encoder."""
    tok = tok.astype(np.float32)
    tc = (tok - tok.mean(0)) / (tok.std(0) + 1e-6)   # standardise, so a few huge features do not dominate
    u, s, _ = np.linalg.svd(tc, full_matrices=False)
    pcs = u[:, :3] * s[:3]
    lo, hi = np.percentile(pcs, 2, 0), np.percentile(pcs, 98, 0)
    return np.clip((pcs - lo) / (hi - lo + 1e-9), 0, 1).reshape(GRID, GRID, 3), float((s[:3] ** 2).sum() / (s ** 2).sum())


def fig_embedding(a, member=0):
    panels = [(f"блок {i + 1}", a["shared_tokens"][i]) for i in SHOW_BLOCKS] + [("блок 27 + LN", a["members"][member]["tokens"])]
    fig, ax = plt.subplots(1, len(panels) + 1, figsize=(11, 2.6))
    ax[0].imshow(a["resized"])
    _img_axes(ax[0], "снимок")
    for axi, (t, tok) in zip(ax[1:], panels):
        rgb, share = _pca_rgb(tok)
        axi.imshow(rgb, interpolation="nearest")
        _img_axes(axi, f"{t} ({share:.0%})")
    fig.suptitle("Векторы патчей по глубине: 3 главные компоненты → RGB (в скобках — доля разброса). "
                 "Одинаковый цвет = энкодер считает патчи похожими", fontsize=9, color=TEXT2)
    fig.tight_layout()
    return fig


def fig_blocks(a):
    fig, ax = plt.subplots(figsize=(11, 3.4))
    n_sh = len(a["shared_update"])
    xs = np.arange(1, n_sh + 1)
    ax.plot(xs, a["shared_update"], color=ENSEMBLE, lw=2, marker="o", ms=4, label="блоки 1–23: общие, заморожены")
    for m, (d, col) in enumerate(zip(a["members"], MEMBER)):
        ax.plot(np.arange(n_sh, n_sh + N_TAIL + 1), [a["shared_update"][-1]] + d["update"], color=col, lw=2, marker="o", ms=4,
                label=f"модель {m + 1}: блоки 24–27 дообучены")
    ax.axvspan(n_sh + 0.5, n_sh + N_TAIL + 0.5, color="#f3f3f3", zorder=0)
    ax.set_xticks(range(1, n_sh + N_TAIL + 1))
    ax.set_xlabel("номер блока трансформера")
    ax.set_ylabel("‖изменение‖ / ‖вход‖")
    ax.set_title("Насколько каждый блок меняет векторы патчей (среднее по 729 патчам)")
    ax.set_xlim(0.5, n_sh + N_TAIL + 0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4)
    fig.tight_layout()
    return fig


def fig_attention(a, member=0):
    maps = [(f"блок {i + 1} (общий)", a["shared_attn"][i]) for i in SHOW_BLOCKS] + \
           [(f"блок 27, модель {member + 1}", a["members"][member]["attn_last"])]
    fig, ax = plt.subplots(1, len(maps), figsize=(11, 2.9))
    from matplotlib.colors import LogNorm
    for axi, (t, m) in zip(ax, maps):
        r = m / m.mean()
        hi = max(np.percentile(r, 99.5), 2.0)
        _overlay(axi, a, np.clip(r, 1, hi), SEQ, LogNorm(1, hi), np.log(np.clip(r, 1, hi)) / np.log(hi), title=t)
    fig.suptitle("Внимание: какие патчи получают больше внимания, чем в среднем (прозрачно = среднее или меньше)",
                 fontsize=10, color=TEXT2)
    fig.tight_layout()
    return fig


def fig_pooling(a, top=12):
    c = a["decision"]["argmax"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[1.6, 1]))
    for m, (d, col) in enumerate(zip(a["members"], MEMBER)):
        ax[0].plot(d["z"], color=col, lw=0.7, alpha=0.85, label=f"модель {m + 1}")
    ax[0].set_xlim(0, len(a["members"][0]["z"]))
    z = np.stack([d["z"] for d in a["members"]])
    out = np.nonzero(np.abs(z).max(0) > 4)[0]
    ax[0].set_ylim(-4.5, 4.5)
    if len(out):
        ax[0].text(0.01, 0.02, f"за шкалой: признаки {', '.join(map(str, out[:6]))} (до {np.abs(z).max():.0f})",
                   transform=ax[0].transAxes, fontsize=7, color=TEXT2)
    ax[0].set_title("Вектор снимка: среднее 729 патчей → LayerNorm (1152 числа)")
    ax[0].set_xlabel("номер признака")
    ax[0].legend(loc="upper right", ncol=3)
    t = a["members"][0]["terms"]
    marg = t[c] - (t.sum(0) - t[c]) / 2
    idx = np.argsort(-np.abs(marg))[:top][::-1]
    ax[1].barh(range(top), marg[idx], color=[DIV(0.92) if v > 0 else DIV(0.08) for v in marg[idx]], edgecolor=SURFACE, lw=1.5)
    ax[1].set_yticks(range(top), [f"признак {i}" for i in idx])
    ax[1].axvline(0, color=TEXT2, lw=0.8)
    ax[1].set_title(f"Модель 1: признаки, сильнее всего\nдвигающие к {DEGREES[c]} степени")
    ax[1].set_xlabel("вклад в разницу логитов")
    fig.tight_layout()
    return fig


def fig_head(a):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    w = 0.2
    for m, (d, col) in enumerate(zip(a["members"], MEMBER)):
        x = np.arange(3) + (m - 1.5) * w
        ax[0].bar(x, d["logits"], w, color=col, edgecolor=SURFACE, lw=2, label=f"модель {m + 1}")
        ax[1].bar(x, d["probs"], w, color=col, edgecolor=SURFACE, lw=2, label=f"модель {m + 1}")
    x = np.arange(3) + 1.5 * w
    ax[1].bar(x, a["probs_ens"], w, color=ENSEMBLE, edgecolor=SURFACE, lw=2, label="ансамбль (среднее)")
    for xi, v in zip(x, a["probs_ens"]):
        ax[1].text(xi, v + 0.02, f"{v:.0%}", ha="center", fontsize=8, weight="bold")
    for axi, t in zip(ax, ["Логиты z (выход Linear 1152 → 3)", "Вероятности p = softmax(z)"]):
        axi.set_xticks(np.arange(3), [f"{k} степень" for k in DEGREES])
        axi.set_title(t)
        axi.axhline(0, color=TEXT2, lw=0.8)
    ax[1].set_ylim(0, 1.1)
    ax[1].legend(loc="upper right", fontsize=7)
    ax[0].legend(loc="best", fontsize=7)
    fig.tight_layout()
    return fig


def fig_contrib(a):
    maps = a["contrib_ens"]
    v = np.abs(maps).max()
    norm = TwoSlopeNorm(0, -v, v)
    fig, ax = plt.subplots(1, 4, figsize=(11, 3.1), gridspec_kw=dict(width_ratios=[1, 1, 1, 0.06]))
    for c in range(3):
        mark = " ← ответ" if c == a["decision"]["argmax"] else ""
        im = _overlay(ax[c], a, maps[c], DIV, norm, np.abs(maps[c]) / v * 1.6, title=f"за/против {DEGREES[c]} степени{mark}")
    cb = fig.colorbar(im, cax=ax[3])
    cb.set_label("вклад патча, логит", color=TEXT2)
    fig.suptitle("Красное — участок толкает к этой степени, синее — от неё (точное разложение, среднее 3 моделей)",
                 fontsize=10, color=TEXT2)
    fig.tight_layout()
    return fig


def fig_decision(a, calib):
    p = a["probs_ens"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    s = 1 - p
    ax[0].bar(np.arange(3), s, 0.55, color=DEGREE, edgecolor=SURFACE, lw=2)
    for al, ls in ((0.10, "-"), (0.05, "--")):
        q = calib["conformal"][f"{al:.2f}"]["q_hat"]
        ax[0].axhline(q, color=MEMBER[1], ls=ls, lw=2, label=f"порог q̂ = {q:.3f} (гарантия {1 - al:.0%})")
    for i, v in enumerate(s):
        ax[0].text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax[0].set_xticks(range(3), [f"{k} степень" for k in DEGREES])
    ax[0].set_ylim(0, 1.15)
    ax[0].set_title("Конформное множество: степень входит, если 1 − p ≤ q̂")
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=7)
    w = 0.35
    for j, (rule, ls) in enumerate((("standard", None), ("cautious", "//"))):
        ec = (p @ np.array(calib["costs"][rule]["C"], float))
        ax[1].bar(np.arange(3) + (j - 0.5) * w, ec, w, color=DEGREE, hatch=ls, edgecolor=SURFACE, lw=2,
                  label=calib["costs"][rule]["name"])
        best = int(ec.argmin())
        ax[1].text(best + (j - 0.5) * w, ec[best] + 0.03, "мин.", ha="center", fontsize=7, weight="bold")
    ax[1].set_xticks(range(3), [f"ответ {k}" for k in DEGREES])
    ax[1].set_title("Ожидаемая цена ответа  E[C] = Σ pᵢ·Cᵢⱼ")
    ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1, fontsize=7)
    fig.tight_layout()
    return fig


def fig_similar(a):
    sims, by_deg = a["similar"], a["similar_by_degree"]
    n = len(sims)
    fig = plt.figure(figsize=(11, 5.0))
    gs = fig.add_gridspec(2, n + 1, height_ratios=[1, 1.25])
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(a["resized"])
    _img_axes(ax, "ваш снимок")
    for k, sm in enumerate(sims):
        axi = fig.add_subplot(gs[0, k + 1])
        axi.imshow(open_ref(sm["path"], 160))
        _img_axes(axi)
        axi.set_title(f"№{k + 1}: {sm['degree']} ст.\n{sm['sim']:.3f}", fontsize=8, weight="normal")
    w = (n + 1) // 3
    for d, sm in enumerate(by_deg):
        axi = fig.add_subplot(gs[1, d * w:(d + 1) * w])
        axi.imshow(open_ref(sm["path"], 240))
        _img_axes(axi)
        axi.set_title(f"самый похожий снимок {sm['degree']} степени\nпохожесть {sm['sim']:.3f}, место {sm['rank']} из {a['n_reference']}",
                      fontsize=9, weight="normal")
    fig.suptitle("Сверху: ближайшие размеченные снимки (по одному из группы похожих). Снизу: лучший пример каждой степени",
                 fontsize=9, color=TEXT2)
    fig.tight_layout()
    return fig


def fig_reliability(calib):
    e = calib["ensemble"]
    cm = np.array(e["confusion_true_rows"])
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    ax[0].imshow(cm / cm.sum(1, keepdims=True), cmap=SEQ, vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            r = cm[i, j] / cm[i].sum()
            ax[0].text(j, i, f"{cm[i, j]}\n{r:.0%}", ha="center", va="center", fontsize=8, color="white" if r > 0.5 else TEXT)
    ax[0].set_xticks(range(3), [f"сказала {k}" for k in DEGREES])
    ax[0].set_yticks(range(3), [f"разметка {k}" for k in DEGREES])
    ax[0].grid(False)
    ax[0].set_title("Ансамбль на снимках вне обучения")
    rec = e["recall_per_degree"]
    ax[1].bar(range(3), rec, 0.55, color=DEGREE, edgecolor=SURFACE, lw=2)
    for i, v in enumerate(rec):
        ax[1].text(i, v + 0.02, f"{v:.0%}", ha="center", fontsize=8)
    ax[1].set_ylim(0, 1.1)
    ax[1].set_xticks(range(3), [f"{k} степень" for k in DEGREES])
    ax[1].set_title("Доля угаданных по каждой степени")
    fig.tight_layout()
    return fig



BURN = "#f47230"     # one highlight colour for burn areas (categorical slot 2)


def _font(size):
    from PIL import ImageFont
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def burn_overlay(a, pil, max_side=900):
    """Photo at display size with the burn probability as an orange glow and a numbered box per burn area."""
    from PIL import ImageDraw, ImageOps
    im = ImageOps.exif_transpose(pil).convert("RGB")
    im.thumbnail((max_side, max_side))
    if max(im.size) < 640:                       # small photos: enlarge for display only
        k = 640 / max(im.size)
        im = im.resize((round(im.size[0] * k), round(im.size[1] * k)), Image.BICUBIC)
    W, H = im.size
    if "burn_prob" not in a:
        return im
    t = a["locator"]["threshold"]
    prob = np.array(Image.fromarray(a["burn_prob"].astype(np.float32), mode="F").resize((W, H), Image.BILINEAR))
    keep = np.clip((prob - (t - 0.12)) / 0.12, 0, 1)[..., None]          # 1 inside the burn mask, soft edge
    out = Image.fromarray((np.array(im, float) * (0.3 + 0.7 * keep)).astype(np.uint8))   # dim everything but the burn
    d = ImageDraw.Draw(out)
    word = "ожог" if a.get("burn_found", True) else "кандидат"
    lw, f = max(2, W // 220), _font(max(14, W // 38))
    for k, r in enumerate(a["burn_regions"]):
        x0, y0, x1, y1 = [v * (W if i % 2 == 0 else H) for i, v in enumerate(r["box"])]
        d.rectangle([x0, y0, x1, y1], outline=BURN, width=lw)
        label = f" {word} {k + 1} · {r['mean_prob']:.0%} "
        tb = d.textbbox((0, 0), label, font=f)
        ty = y0 - (tb[3] - tb[1]) - 6 if y0 > (tb[3] - tb[1]) + 8 else y0 + lw
        d.rectangle([x0, ty, x0 + tb[2] - tb[0] + 4, ty + tb[3] - tb[1] + 6], fill=BURN)
        d.text((x0 + 2, ty + 1), label, fill="white", font=f)
    return out


def burn_crops(a, max_side=420):
    word = "ожог" if a.get("burn_found", True) else "кандидат (ожог не подтверждён)"
    out = []
    for k, r in enumerate(a.get("burn_regions", [])):
        c = r["crop"].copy()
        c.thumbnail((max_side, max_side))
        out.append((c, f"{word} {k + 1}: уверенность {r['mean_prob']:.0%}, {r['area']:.0%} снимка, "
                        f"{r['evidence']:.0%} вклада в ответ"))
    return out


def fig_locate(a):
    from matplotlib.colors import Normalize
    prob, mask = a["burn_prob"], a["burn_mask"]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.7), gridspec_kw=dict(width_ratios=[1, 1, 0.9]))
    sm = _overlay(ax[0], a, prob, SEQ, Normalize(0, 1), np.clip(prob * 1.3, 0, 1), title="Вероятность ожога (патчи)")
    fig.colorbar(sm, ax=ax[0], fraction=0.046)
    dim = a["resized"].astype(float).copy()
    big = np.kron(mask, np.ones((PATCH, PATCH), bool))
    dim[~big] = dim[~big] * 0.25 + 255 * 0.05
    ax[1].imshow(dim.astype(np.uint8))
    for k, r in enumerate(a["burn_regions"]):
        x0, y0, x1, y1 = [v * SIZE for v in r["box"]]
        ax[1].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=BURN, lw=2))
        ax[1].text(x0 + 3, y0 + 14, str(k + 1), color="white", fontsize=9, weight="bold",
                   bbox=dict(fc=BURN, ec="none", pad=1.5))
    _img_axes(ax[1], f"Только участки ожога (порог {a['locator']['threshold']:.2f})")
    vals = [a["burn_area"], a["evidence_in_burn"]]
    ax[2].barh([1, 0], vals, color=[GRIDC, BURN], edgecolor=SURFACE, height=0.55)
    for yv, v in zip([1, 0], vals):
        ax[2].text(v + 0.02, yv, f"{v:.0%}", va="center", fontsize=9)
    ax[2].set_yticks([1, 0], ["площадь снимка", "вклад в ответ\n(красное, этап 6)"])
    ax[2].set_xlim(0, 1.15)
    ax[2].set_title("Участок ожога: площадь и вклад")
    fig.tight_layout()
    return fig

# ---------------- texts ----------------
def algorithms_md(a, calib):
    """Which algorithms produced this answer, with this photo's numbers."""
    kv, ty, e = a["knn_vote"], a["typicality"], calib["ensemble"]
    q = a["decision"]["q_hat"]
    return f"""
| Шаг | Алгоритм | Что сделал с вашим снимком |
|---|---|---|
| Подготовка | бикубическая интерполяция, нормализация в [−1, 1] | {a['original_size'][0]}×{a['original_size'][1]} → 378×378 |
| Признаки | **Vision Transformer** (SigLIP, энкодер Moondream 2): 27 блоков *self-attention* + MLP, 16 голов | 729 патчей → 729 векторов по 1152 числа |
| Дообучение | **transfer learning / fine-tuning** верхних 4 блоков: AdamW, взвешенная кросс-энтропия, label smoothing 0.1, ранняя остановка | блоки 24–27 свои у каждой из 3 моделей |
| Пулинг | **mean pooling** (среднее по патчам) | 729 векторов → 1 вектор |
| Классификатор | LayerNorm + **линейный слой + softmax** (многоклассовая логистическая регрессия) | 3 вероятности у каждой модели |
| Ансамбль | **deep ensemble**: среднее вероятностей 3 моделей | p = {', '.join(f'{v:.2f}' for v in a['probs_ens'])} |
| Ответ | **argmax** или **байесовское решающее правило** с матрицей стоимости ошибок | {DEGREES[a['decision']['argmax']]} степень; осторожно: {DEGREES[a['decision_cautious']['rule_choice']]} |
| Неуверенность | **split conformal prediction** (порог q̂ по снимкам вне обучения) | 1 − p ≤ {q:.3f} → {{{', '.join(map(str, a['decision']['set']))}}} |
| Поиск ожога | **логистическая регрессия по каждому патчу** (вектор блока {a['locator']['block'] + 1} → «ожог / не ожог»), сглаживание 3×3, порог, **связные компоненты** | {('найдено участков: ' + str(len(a['burn_regions'])) + f", {a['burn_area']:.0%} снимка") if a.get('burn_found') else 'ожог не найден'} |
| Похожие снимки | **k ближайших соседей (kNN)** по **косинусной близости** векторов, среднее по 3 моделям; не влияет на ответ | k = {len(a['similar'])}: степени 1/2/3 — {kv[0]:.0%} / {kv[1]:.0%} / {kv[2]:.0%} |
| Типичность | процентиль близости к ближайшему соседу среди {a['n_reference']} размеченных снимков | {ty['percentile']:.0%} |
| Объяснение | **точное аддитивное разложение** логита по патчам; карты внимания; PCA | см. вкладки ниже |
| Данные | **pHash** + union-find для поиска копий; **StratifiedGroupKFold** для честной проверки | 4 202 файла → {calib['n_images']} уникальных |

Качество вне обучения: ансамбль {e['accuracy']:.1%} (сбалансированная {e['balanced_accuracy']:.1%}), одна модель 79.8%.
"""


def summary_md(a, calib):
    d, c = a["decision"], a["decision_cautious"]
    p = a["probs_ens"]
    st = a["sets"]
    if d["rule"] == "cautious":
        head = f"## Ответ (осторожное правило): **{DEGREES[d['rule_choice']]} степень**\nсамая вероятная — {DEGREES[d['argmax']]} степень ({p[d['argmax']]:.0%})"
    else:
        head = f"## Ответ: **{DEGREES[d['argmax']]} степень** ({p[d['argmax']]:.0%})"
    if "burn_found" in a:
        n = len(a["burn_regions"])
        loc_line = (f"**Участок ожога найден** ({n} обл.): {a['burn_area']:.0%} снимка, на него пришлось {a['evidence_in_burn']:.0%} вклада в ответ."
                    if a["burn_found"] else "**Детектор не нашёл участка ожога** — возможно, на снимке не ожог.")
    else:
        loc_line = ""
    lines = [head, loc_line,
             f"**Множество с гарантией {1 - d['alpha']:.0%}: {{{', '.join(map(str, d['set']))}}}**"
             + (" — модель уверена в одной степени" if len(d["set"]) == 1 else " — модель колеблется между этими степенями"),
             "",
             "| | 1 степень | 2 степень | 3 степень |", "|---|---|---|---|",
             "| вероятность (ансамбль) | " + " | ".join(f"{v:.1%}" for v in p) + " |",
             "| разброс между 3 моделями (σ) | " + " | ".join(f"±{v:.1%}" for v in a["probs_std"]) + " |",
             "",
             f"- **С гарантией 90%** степень входит в **{{{', '.join(map(str, st[0.10]))}}}**; с гарантией 95% в **{{{', '.join(map(str, st[0.05]))}}}**.",
             f"- **Осторожное правило** (занизить в 3 раза хуже, чем завысить): **{DEGREES[c['rule_choice']]} степень**.",
             f"- Модели по отдельности: " + ", ".join(f"модель {i + 1} → {DEGREES[int(m['probs'].argmax())]}" for i, m in enumerate(a["members"])) + ".",
             f"- Похожие размеченные снимки ({len(a['similar'])} ближайших): степени " + ", ".join(str(s["degree"]) for s in a["similar"]) + "."]
    if a["warnings"]:
        lines += ["", "**Предупреждения:**"] + [f"- ⚠️ {w}" for w in a["warnings"]]
    e = calib["ensemble"]
    lines += ["", f"<sub>Надёжность в целом: на {e['n']} снимках вне обучения ансамбль совпал с разметкой Kaggle у {e['correct']} "
                  f"({e['accuracy']:.1%}, сбалансированная точность {e['balanced_accuracy']:.1%}). Разметка Kaggle — не диагноз врача. "
                  "Исследовательский прототип: нельзя использовать для лечения.</sub>"]
    return "\n".join(lines)


def stage_md(a, calib, stage):
    m0 = a["members"][0]
    T = a["timings_ms"]
    p = a["probs_ens"]
    d = a["decision"]
    if stage == "input":
        x = a["x"]
        return (f"**Что происходит.** Снимок {a['original_size'][0]}×{a['original_size'][1]} px поворачивается по EXIF, переводится в RGB и "
                f"сжимается до **{SIZE}×{SIZE}** бикубической интерполяцией, без обрезки (как при обучении). Каждое значение пикселя "
                f"0…255 переводится в диапазон [−1, 1]: `x = пиксель / 127.5 − 1`.\n\n"
                f"**Результат.** Тензор 3×{SIZE}×{SIZE} = {3 * SIZE * SIZE:,} чисел; среднее R/G/B: "
                f"{x[0].mean():+.3f} / {x[1].mean():+.3f} / {x[2].mean():+.3f}.\n\n"
                f"**Код:** `burn_core.to_input`. Время: {T['1. Подготовка снимка']:.1f} мс.")
    if stage == "patches":
        return (f"**Что происходит.** Картинка режется на сетку **{GRID}×{GRID} = {GRID * GRID} квадратов** по {PATCH}×{PATCH} px. "
                f"Каждый квадрат (патч) растягивается в строку из {PATCH}·{PATCH}·3 = **588 чисел**. Затем линейный слой "
                f"`patch_emb` (матрица 588→1152) превращает каждую строку в вектор из **1152 чисел**, и к нему прибавляется "
                f"вектор позиции `pos_emb`, чтобы модель знала, где патч находится.\n\n"
                f"Справа показаны 3 патча, которые сильнее всего толкают к ответу «{DEGREES[d['argmax']]} степень» (см. этап «Вклад участков»).\n\n"
                f"**Результат.** Матрица 729×1152. **Код:** `BurnEnsemble._patches`, `vision.patch_emb`. "
                f"Время: {T['2–3. Патчи и эмбеддинг']:.1f} мс.")
    if stage == "encoder":
        return (f"**Что используется.** Визуальный энкодер Moondream 2 (ревизия 2025-06-21, архитектура SigLIP ViT): **27 блоков**, "
                f"в каждом внимание по 16 головам и MLP 1152→4304→1152. Формула блока: `x = x + Attn(LN₁(x))`, затем `x = x + MLP(LN₂(x))`.\n\n"
                f"**Как устроен ансамбль.** Блоки **1–23 заморожены** и одинаковы у всех трёх моделей, поэтому считаются один раз "
                f"({T['4a. Общие блоки 1–23']:.1f} мс). Блоки **24–27** и финальный LayerNorm **дообучены на ожогах** отдельно для каждой "
                f"модели ({T['4b. Свои блоки 24–27 (×3 модели)']:.1f} мс на все три). Три модели различаются только тем, на какой "
                f"1/6 снимков они проверялись во время обучения.\n\n"
                f"**Графики.** Сверху видно, насколько каждый блок меняет векторы. Ниже — карты внимания: какие участки «слушают» "
                f"остальные патчи. Справа на первом графике — 3 главные компоненты итоговых векторов, раскрашенные в RGB: "
                f"участки одного цвета энкодер считает похожими.\n\n"
                f"**Устройство:** {a['device_name']}.")
    if stage == "pooling":
        return (f"**Что происходит.** 729 векторов патчей усредняются в один вектор из 1152 чисел (*mean pooling*). "
                f"Затем голова: `LayerNorm → Dropout(0.3, только при обучении) → Linear(1152 → 3)`. Получаются три числа — "
                f"**логиты** z₁, z₂, z₃.\n\n"
                f"**Почему среднее, а не максимум.** Мы проверяли LSE-пулинг с обучаемым β (от среднего до максимума): модель сама "
                f"выбрала β ≈ 0.5, почти среднее, а чистый максимум дал хуже (75.7% против 77.4%). Признаки степени размазаны по снимку.\n\n"
                f"**Справа:** признаки модели 1, которые сильнее всего двигают к ответу. Логит — это сумма 1152 таких вкладов плюс смещение.\n\n"
                f"Логиты модели 1: " + ", ".join(f"z{k} = {v:+.2f}" for k, v in zip(DEGREES, m0["logits"])) + ".")
    if stage == "head":
        rows = "\n".join(f"| модель {i + 1} | " + " | ".join(f"{v:+.2f}" for v in m["logits"]) + " | " +
                         " | ".join(f"{v:.1%}" for v in m["probs"]) + " |" for i, m in enumerate(a["members"]))
        return (f"**Softmax** превращает логиты в вероятности: `pₖ = exp(zₖ) / Σ exp(zⱼ)`.\n\n"
                f"**Ансамбль** — среднее вероятностей трёх моделей: `p = (p⁽¹⁾ + p⁽²⁾ + p⁽³⁾) / 3`. По неравенству Йенсена "
                f"(−log выпуклый) логарифмическая ошибка среднего не хуже средней ошибки моделей. На наших данных ансамбль дал "
                f"**82.0% против 79.8%** у одной модели — единственный значимый прирост из всех проверенных идей.\n\n"
                f"| | z₁ | z₂ | z₃ | p₁ | p₂ | p₃ |\n|---|---|---|---|---|---|---|\n{rows}\n"
                f"| **ансамбль** | | | | " + " | ".join(f"**{v:.1%}**" for v in p) + " |")
    if stage == "locate":
        L = a["locator"]
        cv = L["cv"]
        regs = a["burn_regions"]
        lines = "\n".join(f"- **ожог {k + 1}:** {r['n_patches']} патчей ({r['area']:.0%} снимка), средняя вероятность {r['mean_prob']:.0%}, "
                           f"в исходных пикселях x {r['box_px'][0]}–{r['box_px'][2]}, y {r['box_px'][1]}–{r['box_px'][3]}" for k, r in enumerate(regs))
        return (f"**Как модель находит ожог.** Берутся векторы 729 патчей после **блока {L['block'] + 1}** энкодера (замороженная, общая часть). "
                f"Для каждого патча **логистическая регрессия** (1152 числа → 1 вероятность) говорит «ожог / не ожог»; затем вероятности "
                f"усредняются с 8 соседями (3×3), патчи выше порога **{L['threshold']:.2f}** образуют маску, а её связные части — рамки "
                f"(поиск связных компонент, `scipy.ndimage.label`).\n\n"
                f"**Обучение.** Рамки ожогов из Skin Burn Dataset (YOLO) → патчи внутри рамки = «ожог», снаружи = «не ожог»; плюс все патчи "
                f"порезов, ссадин, синяков из Wound dataset как «не ожог».\n\n"
                f"**Проверка на снимках вне обучения (5 фолдов по группам):** AUROC по патчам {cv['patch_auroc']:.2f}; самый «горячий» патч "
                f"попадает внутрь размеченной рамки в {cv['pointing_game']:.0%} снимков; среднее совпадение маски с рамками (IoU) "
                f"{cv['mean_iou_best']:.2f}. Как фильтр «ожог / не ожог» на одном источнике (ожоги против других ран Wound dataset): "
                f"AUROC {cv['image_auroc_wound_burns_vs_nonburns']:.2f}. Порог «ожог есть» {L['image_threshold']:.2f} (среднее 36 самых горячих патчей): "
                f"находит {cv['image_threshold_burns_found']:.0%} ожогов, но принимает за ожог {cv['image_threshold_nonburn_flagged']:.0%} других ран.\n\n"
                f"**На вашем снимке:** {'найдено участков: ' + str(len(regs)) if regs else 'участков выше порога нет'}; площадь ожога "
                f"{a['burn_area']:.0%} снимка, а **вклад этого участка в ответ — {a['evidence_in_burn']:.0%}** от всего красного на этапе 6.\n"
                + lines +
                "\n\n⚠️ Рамки в обучении грубые (прямоугольники), поэтому маска тоже приблизительная: это область, а не точный контур раны.")
    if stage == "contrib":
        c = d["argmax"]
        mc = a["contrib_ens"][c]
        return (f"**Как считается.** После усреднения голова линейна, а центрирование в LayerNorm — тоже линейно. Поэтому логит "
                f"раскладывается на сумму вкладов патчей **точно**, без приближений:\n\n"
                f"`zₖ = Σᵢ [Wₖ · (γ ⊙ (tᵢ − mean(tᵢ)))] / (σ·729) + const`, где tᵢ — вектор патча i, σ — разброс усреднённого вектора.\n\n"
                f"Карта показывает вклад в разницу «эта степень минус среднее двух других». Красный — участок за эту степень, синий — против.\n\n"
                f"**Для ответа {DEGREES[c]} степень:** сумма красного {mc[mc > 0].sum():+.2f}, синего {mc[mc < 0].sum():+.2f}. "
                f"Половина положительного вклада собрана в {int((np.cumsum(np.sort(mc[mc > 0])[::-1]) < mc[mc > 0].sum() / 2).sum()) + 1} "
                f"из 729 патчей.\n\n"
                f"⚠️ Ранее проверено: если закрыть саму рану, точность остаётся около 70%. Модель смотрит не только на рану, но и на "
                f"кожу вокруг, фон и освещение.")
    if stage == "decision":
        cf = calib["conformal"]
        ce = calib["costs"]
        q1 = cf["0.10"]
        return (f"**1. Самая вероятная степень:** `argmax p` = **{DEGREES[d['argmax']]}**.\n\n"
                f"**2. Конформное множество** (гарантия покрытия). Порог q̂ подобран на {calib['n_images']} снимках, которые модели "
                f"не видели: степень k входит в множество, если `1 − pₖ ≤ q̂`. Теорема: если новый снимок похож на калибровочные, "
                f"множество содержит правильную степень с вероятностью ≥ 1 − α.\n"
                f"- α = 0.10: q̂ = {q1['q_hat']:.3f} → **{{{', '.join(map(str, a['sets'][0.10]))}}}**. Проверка на половинах групп: покрытие "
                f"{q1['coverage_split_check_mean']:.1%}; одна степень у {q1['share_single']:.0%} снимков, из них верно {q1['accuracy_when_single']:.0%}.\n"
                f"- α = 0.05: q̂ = {cf['0.05']['q_hat']:.3f} → **{{{', '.join(map(str, a['sets'][0.05]))}}}** (покрытие {cf['0.05']['coverage_split_check_mean']:.1%}).\n\n"
                f"**3. Правило с ценой ошибок:** `ответ = argminⱼ Σᵢ pᵢ·Cᵢⱼ`, Cᵢⱼ — цена ответа j при верной степени i. "
                f"Осторожная матрица `{ce['cautious']['C']}` → **{DEGREES[a['decision_cautious']['rule_choice']]} степень**. "
                f"Вне обучения: занижение 3 степени {calib['ensemble']['under_3rd']:.1%} → {ce['cautious']['oof']['under_3rd']:.1%}, "
                f"точность {calib['ensemble']['accuracy']:.1%} → {ce['cautious']['oof']['accuracy']:.1%}. Матрицу должен выбрать врач.")
    if stage == "similar":
        ty = a["typicality"]
        kv = a["knn_vote"]
        return (f"**Что используется.** Вектор снимка (1152 числа, этап 5) сравнивается косинусной близостью с векторами всех "
                f"{calib['n_images']} размеченных снимков; близость усредняется по трём моделям. "
                f"Это не участвует в ответе, а показывает, на что модель «опирается».\n\n"
                f"Степени {len(a['similar'])} ближайших: 1 — {kv[0]:.0%}, 2 — {kv[1]:.0%}, 3 — {kv[2]:.0%}.\n\n"
                f"**Насколько снимок типичен:** максимальная близость {ty['best_sim']:.3f}; у обучающих снимков медиана {ty['ref_median']:.3f}, "
                f"1-й процентиль {ty['ref_p1']:.3f}. Ниже 1-го процентиля — предупреждение «не похоже на обучающие». "
                f"⚠️ Это грубая эвристика: на порезах, ссадинах и синяках (не ожоги) предупреждение срабатывает лишь у 8–17% снимков (AUROC 0.82), а модель всегда называет степень.")
    raise ValueError(stage)


STAGES = [
    ("input", "1. Подготовка снимка", fig_input),
    ("patches", "2. Патчи и эмбеддинг", fig_patches),
    ("encoder", "3. Энкодер (27 блоков)", None),
    ("pooling", "4. Усреднение и голова", fig_pooling),
    ("head", "5. Вероятности и ансамбль", fig_head),
    ("locate", "Где ожог", fig_locate),
    ("contrib", "6. Вклад участков", fig_contrib),
    ("decision", "7. Решение", None),
    ("similar", "8. Похожие снимки", fig_similar),
]


def stage_figures(a, calib, stage):
    if stage == "encoder":
        return [fig_blocks(a), fig_attention(a), fig_embedding(a)]
    if stage == "decision":
        return [fig_decision(a, calib)]
    return [dict((s, f) for s, _, f in STAGES)[stage](a)]
