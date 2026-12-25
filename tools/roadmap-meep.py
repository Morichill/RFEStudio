"""Expand and verify the versioned RFE Studio research backlog."""
import argparse
import csv
import io
from pathlib import Path


DIRECTORY = Path(__file__).resolve().parents[1] / 'docs' / 'roadmap'
SOURCES = {
    'meep': 'https://github.com/NanoComp/meep',
    'gpu': 'https://github.com/iverydj/gpmeep-releases',
    'spec': 'https://github.com/zixiao146-design/optobench',
    'beams': 'https://github.com/DanielKotik/Optical-beams-MEEP',
    'metalens': 'https://github.com/jvckdough/FZP-Metalens-RSoft-Simulations',
    'beef': 'https://github.com/jakeh13/BEEF',
    'purcell': 'https://github.com/HajTand/MEEP-Purcell-Effect',
    'plasmonics': 'https://github.com/0xInfty/PyMeepPlasmonics',
    'ters': 'https://github.com/iverydj/meep-2d-ters-simulation',
    'pillar': 'https://github.com/mingoosam/single_pillar_sim',
    'inverse': 'https://github.com/pberlizov/nanophotonics-inverse-design',
    'hdf5': 'https://github.com/mtav/h5utils',
}
STEPS = (
    ('Постановка', 'Зафиксировать входы, единицы, цель и границы применимости для выбранного сценария.'),
    ('Независимый эталон', 'Сохранить аналитический ответ, опубликованные данные или воспроизводимый расчёт другим методом с метрикой и допуском.'),
    ('Контракт данных', 'Создать версионированный входной пример и проверить отказ при нарушении обязательных условий.'),
    ('Реализация', 'Получить результат для примера через штатную точку входа и сохранить входы и конфигурацию движка.'),
    ('Предельные случаи', 'Добавить контрольные точки по обе стороны рабочей области и проверить принятые инварианты результата.'),
    ('Чувствительность', 'Варьировать параметры, определяющие точность или полноту результата, и зафиксировать устойчивый диапазон.'),
    ('Сверка с эталоном', 'Сопоставить результаты с независимым эталоном по утверждённому допуску и сохранить остатки сравнения.'),
    ('Ресурсы и масштабирование', 'Измерить время и пик памяти для опорного и увеличенного входа на заявленных устройствах, включая VRAM при запуске GPU.'),
    ('Интеграция и восстановление', 'Проверить сохранение, повторное открытие и реакцию на прерывание на заявленных платформах.'),
    ('Публикация и критерий готовности', 'Связать пример, отчёт, источники и ограничения с карточкой функции и записать результат проверок.'),
)


def load_catalog():
    return [line.strip() for line in (DIRECTORY / 'catalog.txt').read_text(encoding='utf-8').splitlines()
            if line.strip() and not line.startswith('#')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='verify the existing CSVs without editing them')
    args = parser.parse_args()
    lines = load_catalog()
    if len(lines) != 120:
        parser.error('Expected 40 catalog blocks of three lines each.')
    output = DIRECTORY / 'steps'
    if not args.check:
        output.mkdir(exist_ok=True)
    filenames = set()
    index = ['# Направления дорожной карты Meep', '', '| Этап | Направление | Шаги |', '|---:|---|---|']
    number = 0
    previous_phase = 1
    for header, features, scenarios in zip(lines[::3], lines[1::3], lines[2::3]):
        phase, slug, track, source_keys = (field.strip() for field in header.split('|'))
        features = [field.strip() for field in features.split(';')]
        scenarios = [field.strip() for field in scenarios.split(';')]
        if (len(set(features)) != 10 or len(features) != 10 or len(set(scenarios)) != 5
                or len(scenarios) != 5 or not all(features + scenarios)
                or not previous_phase <= int(phase) <= 4):
            parser.error(f'Invalid feature list, scenario list or phase for {slug}.')
        previous_phase = int(phase)
        path = output / f'{slug}.csv'
        if path.name in filenames:
            parser.error(f'Duplicate track {slug}.')
        filenames.add(path.name)
        first = number + 1
        stream = io.StringIO(newline='')
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('id', 'phase', 'track', 'feature', 'scenario', 'action', 'acceptance', 'depends_on', 'references'))
        for feature in features:
            for scenario in scenarios:
                start = number
                for action, accepted in STEPS:
                    number += 1
                    dependency = f'M-{number-1:05d}' if number > start + 1 else ''
                    writer.writerow((f'M-{number:05d}', phase, track, feature, scenario, action, accepted,
                                     dependency, ' '.join(SOURCES[key] for key in source_keys.split())))
        data = stream.getvalue().encode('utf-8')
        if args.check:
            if not path.is_file() or path.read_bytes() != data:
                parser.error(f'Generated backlog differs from {path}.')
        else:
            path.write_bytes(data)
        index.append(f'| {phase} | [{track}](steps/{path.name}) | M-{first:05d}–M-{number:05d} |')
    if number != 20_000 or {path.name for path in output.glob('*.csv')} != filenames:
        parser.error('Expected exactly 20,000 steps across the 40 catalog tracks.')
    path = DIRECTORY / 'tracks.md'
    data = ('\n'.join(index) + '\n').encode('utf-8')
    if args.check:
        if not path.is_file() or path.read_bytes() != data:
            parser.error(f'Generated index differs from {path}.')
    else:
        path.write_bytes(data)
    print(f'{number:,} ordered steps in {len(filenames)} tracks')


if __name__ == '__main__':
    main()
