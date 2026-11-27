"""Local web app: upload a burn photo and see every step of how the ensemble reaches its answer.

  .venv\\Scripts\\python app.py          then open http://127.0.0.1:7860

Runs only on this computer (no public link); photos are not sent anywhere.
Research prototype, not a medical device.
"""
import io, sys, time
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
import burn_core
import burn_viz as V

print("Загрузка моделей…", flush=True)
ENS = burn_core.BurnEnsemble(ROOT)
CAL = ENS.calib
print(f"Готово за {ENS.load_seconds:.1f} с на {ENS.device}", flush=True)
N_FIGS = {"encoder": 3}


def to_pil(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf)


def examples():
    ev = pd.read_csv(ROOT / "data" / "eval_set.csv")
    ev = ev[ev.degree > 0]
    out = []
    for k in (1, 2, 3):
        for p in ev[ev.degree == k].path.sample(2, random_state=7):
            out.append([str(ROOT / p.replace("\\", "/"))])
    out = [e for e in out if Path(e[0]).exists()]
    cut = sorted((ROOT / "data" / "yasinpratomo_wound" / "Wound_dataset" / "Cut").glob("*.jpg"))
    if cut:
        out.append([str(cut[3])])
    return out


NEAR_COPY_SIM = 0.99   # pHash misses re-cropped copies (e.g. 640x640 vs 220x133 of one photo); flag them for a visual check


def thumb(path, size=320):
    im = V.open_ref(path)
    im.thumbnail((size, size))
    return im


def similar_galleries(a):
    top = []
    for k, sm in enumerate(a["similar"]):
        cap = f"№{k + 1} · {sm['degree']} степень · похожесть {sm['sim']:.3f}"
        if sm["copy"]:
            cap += f" · копия вашего снимка (pHash, Хэмминг {sm['phash_dist']})"
        elif sm["sim"] >= NEAR_COPY_SIM:
            cap += " · возможно, тот же снимок в другой обрезке"
        top.append((thumb(sm["path"]), cap))
    by = [(thumb(sm["path"], 420), f"{sm['degree']} степень: самый похожий пример · похожесть {sm['sim']:.3f} · место {sm['rank']} из {a['n_reference']}")
          for sm in a["similar_by_degree"]]
    kv = a["knn_vote"]
    note = (f"**{len(a['similar'])} ближайших размеченных снимков** (k ближайших соседей по косинусной близости признаков энкодера, "
            f"среднее по 3 моделям; по одному снимку из каждой группы почти одинаковых). Их степени: 1 — {kv[0]:.0%}, 2 — {kv[1]:.0%}, "
            f"3 — {kv[2]:.0%}. Соседи не участвуют в ответе: они показывают, с какими снимками модель считает ваш похожим.")
    if any(sm["copy"] for sm in a["similar"]):
        note += ("\n\n⚠️ Ваш снимок есть в размеченном наборе (совпадение перцептивного хеша pHash, расстояние Хэмминга ≤ 4 — тот же "
                 "критерий, что при удалении копий): модель видела его при обучении, поэтому ответ здесь не является честной проверкой.")
    elif any(sm["sim"] >= NEAR_COPY_SIM for sm in a["similar"]):
        note += ("\n\n⚠️ Один из соседей почти совпадает по признакам (похожесть ≥ 0.99). Перцептивный хеш его не считает копией, "
                 "но это может быть тот же снимок с другой обрезкой или пропорциями: сравните глазами.")
    return note, top, by


def pipeline_md(a):
    T = a["timings_ms"]
    total = sum(T.values())
    steps = " → ".join(f"**{k.split('. ', 1)[-1]}** <sub>{v:.0f} мс</sub>" for k, v in T.items())
    return f"**Путь снимка ({total:.0f} мс на {a['device_name']}):** {steps}"


def run(img, level, rule):
    if img is None:
        raise gr.Error("Сначала загрузите фото.")
    alpha = 0.10 if level.startswith("90") else 0.05
    rule_key = "cautious" if rule.startswith("Осторож") else "standard"
    t = time.time()
    a = ENS.analyze(img, alpha=alpha, rule=rule_key)
    note, top, by = similar_galleries(a)
    outs = [V.burn_overlay(a, img), V.burn_crops(a), V.summary_md(a, CAL), to_pil(V.fig_head(a)), note, top, by,
            V.algorithms_md(a, CAL), pipeline_md(a)]
    for key, title, _ in V.STAGES:
        outs.append(V.stage_md(a, CAL, key))
        figs = V.stage_figures(a, CAL, key)
        outs += [to_pil(f) for f in figs]
    print(f"анализ + графики: {time.time() - t:.2f} с", flush=True)
    return outs


def intro_md():
    e, c = CAL["ensemble"], CAL["conformal"]["0.10"]
    loc = ENS.loc["cv"] if ENS.loc is not None else {"image_auroc_wound_burns_vs_nonburns": float("nan"),
                                                      "image_threshold_burns_found": float("nan"), "image_threshold_nonburn_flagged": float("nan")}
    return f"""
### Как устроена модель
1. **Данные.** 4 202 файла из трёх открытых наборов Kaggle. Копии и почти-копии найдены перцептивным хешем и объединены:
осталось **{CAL['n_images']} уникальных снимков с одной надёжной степенью** ({CAL['class_counts'][0]} / {CAL['class_counts'][1]} / {CAL['class_counts'][2]} по степеням 1/2/3).
2. **Энкодер.** Визуальная часть Moondream 2 (SigLIP ViT, 27 блоков, ~400 млн параметров), предобученная на миллионах обычных фото.
Дообучены только последние 4 блока и голова на 3 класса.
3. **Ансамбль.** Три такие модели с разными разбиениями на обучение/проверку; ответ — среднее их вероятностей.
4. **Решение.** Самая вероятная степень + конформное множество с гарантией покрытия + осторожное правило с ценой ошибок.

### Насколько можно верить
- Проверка вложенной кросс-валидацией: каждая модель оценивалась на снимках, которых не видела; похожие снимки не разносились по обучению и проверке.
- Ансамбль: **{e['accuracy']:.1%}** совпадений с разметкой ({e['correct']} из {e['n']}), сбалансированная точность **{e['balanced_accuracy']:.1%}**,
взвешенная каппа {e['kappa_quadratic']:.2f}. Одна модель — 79.8%. Без удаления копий оценка завысилась бы до 92.4%.
- Множество 90%: в проверках правильная степень попадала в него в **{c['coverage_split_check_mean']:.1%}** случаев;
одну степень модель называет у {c['share_single']:.0%} снимков, и тогда права в {c['accuracy_when_single']:.0%}.
- **Ограничения.** Метки — подписи наборов Kaggle, а не диагноз врача. На снимках из другого источника точность около 52%.
Модель всегда называет степень, даже если на фото не ожог (пример с порезом есть среди примеров). Поэтому добавлен детектор участка ожога: он отличает ожог от другой раны того же набора с AUROC {loc['image_auroc_wound_burns_vs_nonburns']:.2f}
и при пороге, находящем {loc['image_threshold_burns_found']:.0%} ожогов, всё ещё принимает за ожог {loc['image_threshold_nonburn_flagged']:.0%} других ран.
Это фильтр-подсказка, а не гарантия.
Если закрыть саму рану, точность остаётся около 70%: модель смотрит и на окружение.
"""


EXAMPLES = examples()

CSS = """
.gradio-container {max-width: 1600px !important}
#summary h2 {margin-top: 0}
.stage-img img {object-fit: contain}
footer {display: none !important}
"""

with gr.Blocks(title="Степень ожога: как думает модель", css=CSS, theme=gr.themes.Soft(primary_hue="blue")) as demo:
    gr.Markdown("# Степень ожога по фото — пошагово\n"
                "Загрузите снимок ожога: модель определит степень (1, 2 или 3) и покажет каждый шаг — от пикселей до ответа. "
                "**Исследовательский прототип, не медицинский инструмент.** Работает только на этом компьютере, фото никуда не отправляются.")
    with gr.Row():
        with gr.Column(scale=1, min_width=320):
            inp = gr.Image(type="pil", label="Фото ожога", sources=["upload", "clipboard", "webcam"], height=320)
            level = gr.Radio(["90%", "95%"], value="90%", label="Гарантия для множества степеней")
            rule = gr.Radio(["Обычное", "Осторожное (занизить хуже, чем завысить)"], value="Обычное", label="Правило ответа")
            btn = gr.Button("Определить степень", variant="primary", size="lg")
        with gr.Column(scale=1, min_width=360):
            located = gr.Image(label="Где модель видит ожог (ярко — участок ожога, затемнено — остальное; рамки — найденные участки)",
                               interactive=False, height=320, show_download_button=True)
            crops = gr.Gallery(label="Участки ожога крупно (из исходного снимка)", columns=2, rows=1, height=230,
                               object_fit="contain", allow_preview=True)
        with gr.Column(scale=1, min_width=420):
            summary = gr.Markdown("Здесь появится ответ.", elem_id="summary")
    probs = gr.Image(label="Логиты и вероятности трёх моделей и ансамбля", interactive=False, show_download_button=True)
    if EXAMPLES:
        gr.Examples(EXAMPLES, [inp], label="Примеры: по 2 снимка каждой степени из обучающего набора (модель их видела) и 1 порез — не ожог",
                    examples_per_page=7)

    gr.Markdown("## Похожие ожоги из размеченного набора")
    sim_note = gr.Markdown("Появятся после анализа.")
    sim_top = gr.Gallery(label="Ближайшие снимки", columns=8, rows=1, height=230, object_fit="cover", allow_preview=True)
    sim_deg = gr.Gallery(label="Самый похожий пример каждой степени — для сравнения", columns=3, rows=1, height=360,
                         object_fit="contain", allow_preview=True)
    with gr.Accordion("Какие алгоритмы использованы", open=True):
        algos = gr.Markdown("Появится после анализа.")
    pipe = gr.Markdown()

    stage_outs = []
    with gr.Tabs():
        for key, title, _ in V.STAGES:
            with gr.Tab(title):
                md = gr.Markdown()
                figs = [gr.Image(show_label=False, interactive=False, elem_classes="stage-img") for _ in range(N_FIGS.get(key, 1))]
                stage_outs += [md] + figs
        with gr.Tab("О модели и надёжности"):
            gr.Markdown(intro_md())
            gr.Image(to_pil(V.fig_reliability(CAL)), show_label=False, interactive=False)

    outputs = [located, crops, summary, probs, sim_note, sim_top, sim_deg, algos, pipe] + stage_outs
    btn.click(run, [inp, level, rule], outputs)
    inp.change(lambda i, l, r: run(i, l, r) if i is not None else [gr.skip()] * len(outputs), [inp, level, rule], outputs)
    level.change(lambda i, l, r: run(i, l, r) if i is not None else [gr.skip()] * len(outputs), [inp, level, rule], outputs)
    rule.change(lambda i, l, r: run(i, l, r) if i is not None else [gr.skip()] * len(outputs), [inp, level, rule], outputs)

class TunnelHttps:
    """VS Code port forwarding (*.devtunnels.ms) and GitHub Codespaces (*.app.github.dev) serve the page over https but do not send X-Forwarded-Proto,
    so Gradio would build http:// URLs and the browser blocks the upload. Mark such requests as https."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            hd = dict(scope["headers"])
            host = (hd.get(b"x-forwarded-host") or hd.get(b"host") or b"").split(b",")[0].strip()
            if host.endswith((b".devtunnels.ms", b".app.github.dev")):
                rest = [(k, v) for k, v in scope["headers"] if k not in (b"x-forwarded-proto", b"x-forwarded-host")]
                scope = dict(scope, headers=rest + [(b"x-forwarded-proto", b"https"), (b"x-forwarded-host", host)])
        await self.app(scope, receive, send)


if __name__ == "__main__":
    import os, threading, webbrowser
    import uvicorn
    from fastapi import FastAPI

    server = FastAPI()
    server.add_middleware(TunnelHttps)
    server = gr.mount_gradio_app(server, demo.queue(), path="")
    if os.environ.get("BURN_NO_BROWSER") != "1":
        threading.Timer(3, lambda: webbrowser.open("http://127.0.0.1:7860")).start()
    print("* Running on local URL:  http://127.0.0.1:7860", flush=True)
    uvicorn.run(server, host="127.0.0.1", port=7860, log_level="warning")
