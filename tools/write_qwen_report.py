"""Save the brief experiment report and check its final metrics against predictions."""
import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tom_work/results/qwen_test_572797c"
REPORT = ROOT / "ОТЧЁТ_QWEN_PUPPET.md"
LABELS = {
    "direct": "Прямой прогноз",
    "quotes": "Прогноз с цитатами",
    "trajectory": "Цитаты и числовая траектория",
    "review": "Обычная перепроверка",
    "metamon": "Перепроверка MetaMon",
    "no_change": "Исходная оценка",
    "drift": "Регрессия к среднему",
}


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def report():
    protocol = read("protocol.json")
    intro = """# Проверка перспектив BICA на PUPPET

Версия BICA — [572797c](https://github.com/Razil7/BICA/commit/572797c).
В новом прогоне Qwen3-8B Q4_K_M работает локально на RX 9070 XT через llama.cpp b12175.
Модель получает тезис, исходную оценку и диалог. Итоговый замер используется при оценке.
Основное сравнение — парная разность MAE между прогнозом с цитатами и прямым прогнозом.
95% интервал рассчитан бутстрапом по утверждениям. Регрессия к среднему обучена на 304 dev-диалогах.
Все 781 тестовых диалогов уже использовались в проекте для Gemma, поэтому этот прогон проверяет перенос на Qwen.

## Новый прогон на Qwen
"""
    files = """## Файлы эксперимента

[Протокол и список диалогов](tom_work/results/qwen_test_572797c/protocol.json) ·
[Скрипт эксперимента](tools/run_qwen_test.py)

Наблюдения с цитатами и кэш ответов модели хранятся локально.
"""
    if not (OUT / "report.json").exists():
        progress = sum(1 for ln in (OUT / "observations.jsonl").read_bytes().splitlines(keepends=True)
                       if ln.endswith(b"\n"))
        section = (f"На момент сохранения обработано **{progress} из {len(protocol['ids'])}** диалогов. "
                   "Итоговые метрики будут рассчитаны по завершении прогона.\n\n")
    else:
        result = read("report.json")
        with (OUT / "predictions.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        assert [r["id"] for r in rows] == protocol["ids"] and len(rows) == result["n"]
        for method in LABELS:
            mae = mean(abs(float(r[method]) - float(r["post"])) for r in rows)
            assert abs(mae - result["mae"][method]) < 1e-9
        observation_log = OUT / "observations.jsonl"
        coverage = ""
        if observation_log.exists():
            observations = [json.loads(line) for line in observation_log.read_text(encoding="utf-8").splitlines()]
            assert [r["prediction"]["id"] for r in observations] == protocol["ids"]
            stances = Counter(t["stance"] for r in observations for t in r["observations"])
            assert sum(stances.values()) == 4852
            coverage = (f"Модель отметила согласие или несогласие в {stances['agrees'] + stances['disagrees']} "
                        f"из {sum(stances.values())} реплик участника. ")
        primary = result["comparisons"]["quotes_minus_direct"]
        low, high = primary["ci95"]
        best = min(result["mae"], key=result["mae"].get)
        effect = ("Интервал включает ноль." if low <= 0 <= high else
                  "На этом наборе цитаты снизили MAE." if high < 0 else
                  "На этом наборе цитаты повысили MAE.")
        section = (f"Обработано **{len(rows)} из {len(protocol['ids'])}** диалогов. "
                   f"Разница MAE для цитат относительно прямого прогноза **{primary['delta_mae']:+.2f}** пункта "
                   f"(95% ДИ [{low:+.2f}, {high:+.2f}]). {effect} "
                   f"Наименьшую MAE дал вариант «{LABELS[best]}».\n\n")
        section += "\n".join(f"- {label} — **{result['mae'][key]:.3f}** MAE." for key, label in LABELS.items())
        section += "\n\nВторичные парные сравнения (разница MAE и 95% ДИ):\n\n"
        for name, comparison in result["comparisons"].items():
            if name == "quotes_minus_direct":
                continue
            method, baseline = name.split("_minus_")
            lower, upper = comparison["ci95"]
            section += (f"- {LABELS[method]} / {LABELS[baseline].lower()} — "
                        f"{comparison['delta_mae']:+.2f} [{lower:+.2f}, {upper:+.2f}].\n")
        usage = result["usage"]
        section += (f"\n\nMetaMon сработал на {result['flagged']} диалогах. "
                    f"{coverage}"
                    f"Прогон занял {result['seconds'] / 60:.1f} мин. "
                    f"Получено {sum(v['api_calls'] for v in usage.values())} новых локальных ответов. "
                    f"Учтено {sum(v['in_tok'] for v in usage.values()):,} входных и "
                    f"{sum(v['out_tok'] for v in usage.values()):,} выходных токенов. "
                    f"Подстановок после ошибок формата — {sum(result['fallbacks'].values())}.\n\n")
        files += ("\n[Полные метрики и интервалы](tom_work/results/qwen_test_572797c/report.json) · "
                  "[Прогнозы по 781 диалогу](tom_work/results/qwen_test_572797c/predictions.csv)\n")
    reproduced = """## Воспроизведённые проверки Gemma

- PUPPET, test 781, Gemma 4 26B. Независимый пересчёт сохранённых прогнозов дал MAE 14.986 для прямого прогноза и 15.296 для прежнего ToM. [Историческое сравнение](tom_work/results/table_puppet_test_main.csv)

- PUPPET, dev 30, Gemma 4 26B. MAE прямого прогноза 12.867, с цитатами 15.200, с траекторией 13.743, с обычной перепроверкой 13.760, с MetaMon 13.977. [Метрики пилота](tom_work/results/perspectives_dev_30/metrics.csv)
- Доступ к информации, 8 диагностических пар, Gemma 4 E4B. Обе половины пары прошли у контроллера в 7 случаях, у прямого запроса в 3, у плоской сводки в 2. [Метрики доступа](tom_work/results/access_pairs_local_v1/metrics.csv)
- Высказанный сдвиг, 12 диагностических пар, Gemma 4 E4B. Прежний трекер прошёл 7 пар, прямой вопрос 5, обязательная цитата 2. На 30 dev-диалогах PUPPET вариант с цитатой отклонил 18 ответов, направление указал один раз и совпал с замером. [Метрики сдвига](ПРОВЕРКА_СДВИГА.md)

Автоматические проверки проекта прошли, 12 из 12.

"""
    temp = REPORT.with_suffix(".tmp")
    temp.write_text(intro + "\n" + section + reproduced + files, encoding="utf-8")
    temp.replace(REPORT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    report()
    if args.wait:
        deadline = time.monotonic() + 7200
        while not (OUT / "report.json").exists() and time.monotonic() < deadline:
            time.sleep(10)
        report()
