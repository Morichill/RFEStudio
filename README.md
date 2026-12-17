# RFE Studio 3.5 Native

Офлайн-приложение для Windows 11 x64 и ARM64. Встроенный PyMeep 1.36.0 выполняет FDTD на CPU. Для GPU используются отдельные решатели WebGPU. Программа хранит оптические константы и справочники стекла локально.

По умолчанию загрузчик запускает нативный Windows Python с модулем `_meep.pyd`. Виртуализация, WSL и системный Python на компьютере пользователя не требуются. Окно работает через установленный Edge или Chrome. См. [первый запуск и переход с WSL](Launcher.md), [руководство](START_RU.txt), [проверку ресурсов](docs/Resources.md) и [3D CAD](docs/CAD35.md).

## Сборка Windows

Нужны Git LFS и Python 3.11+ для сборочных сценариев. В командах PowerShell `python` можно заменить на `py -3`. Для установщика нужен Go 1.24+ в PATH. Проверены Python 3.12.4 и Go 1.27.5 на Windows x64.

```powershell
git lfs install
git clone https://github.com/Morichill/RFEStudio.git
cd RFEStudio
git lfs pull --include="platform/*/NativeRuntime.zip"
python -B tools/release.py all --rebuild-launcher
```

В `out` появятся `RFEStudio_3.5_Native_Setup_x64.exe` и `RFEStudio_3.5_Native_Setup_ARM64.exe`. Для одной архитектуры замените `all` на `amd64` или `arm64`. Сценарий проверяет SHA-256 среды, PE-файлы, CRC и содержимое встроенного ZIP. Подпись установщика не предусмотрена. Числовая версия продукта и имена регистрации обновлений сохранены от 3.5.0.

Для запуска без Go используйте `python -B tools/release.py amd64 --stage-only`, затем `out\amd64\RFEStudio.exe`. Целевой каталог должен отсутствовать. Можно задать другой корень через `--out`. При изменении исходников загрузчика укажите `--rebuild-launcher`. Запускайте из чистого дерева, храните свои проекты и ключи вне каталогов поставки.

## Пересборка MEEP

Готовые `platform/<архитектура>/NativeRuntime.zip` находятся в Git LFS. После их получения упаковка выполняется без сети. Для изменения среды на Windows x64 используйте Python 3.12+ и curl.exe.

```powershell
python tools/native.py all
python -B tools/release.py all --rebuild-launcher
```

Сценарий скачивает зависимости в `out/deps`, сверяет [точные URL и SHA-256](tools/native-lock.json), запускает SWIG и LLVM-MinGW и обновляет архивы и их контрольные суммы. Для повторного запуска с полным кэшем используйте `python tools/native.py all --offline`. При смене версий используйте чистый каталог сборки. Изменения вносятся в [сценарий сборки](tools/native.py), временные исходники находятся в `out/native-build`.

В комплекте CPython 3.13.12, NumPy 2.4.4, SciPy 1.17.1 и последовательный Meep двойной точности с геометрией libctl 4.7.1. Это сборка для задач RFE Studio. Она не включает MPI, MPB, HDF5, Harminv, Scheme и визуализацию Matplotlib. Интерфейс строит графики в браузере. Исходники Meep и libctl, отдельный файл генератора MT19937 из того же тега Meep, параметры сборки и лицензии находятся в `runtime` и `runtime/sources`. Вызовы FDTD в Python общие для всех платформ. Отдельных установщиков Linux и macOS пока нет.

## Проверка

Из корня проекта после `--stage-only` выполните на соответствующей Windows

```powershell
out\amd64\runtime\python.exe -X utf8 -B tools/test-native.py
Push-Location setup
go test -buildvcs=false -tags=uninstaller -v ./...
Pop-Location
python setup/resources/check.py
```

Для Windows ARM подставьте `arm64`. Тест запускает расчёт тонкой плёнки через API, сверяет его с формулами Френеля, проверяет отмену и освобождение резерва, затем запускает 170 тестов встроенной среды. Тег Go позволяет проверить механизм установки без подготовленного payload.zip. Для проверки через интерфейс выберите «?» → «Проверить установку».

На Linux x86-64 доступна отдельная проверка старого образа через `bash tools/test-linux.sh`. Для неё нужны образ x64 из LFS, GNU tar, chroot, unshare и разрешённые пользовательские пространства имён. При наличии совместимого PyMeep, NumPy и SciPy можно запустить `python3 app/server.py --port 8790` и открыть http://127.0.0.1:8790. Сервер предназначен только для loopback.

## Происхождение

Тег `handover-3.5` фиксирует полученное дерево до перехода на Windows PyMeep. История Git до передачи не сохранилась. Коммиты импорта сгруппированы по компонентам. Сведения о прежних результатах приведены в [инженерных заметках](handover/NOTES_RU.md) и [истории](handover/CHAT_RU.md).

Файл `SHA256SUMS.txt` и команда `python tools/verify.py` относятся к исходной передаче. Даже на теге есть одно расхождение из 261 записи — отсутствовал `setup/build.py`. В текущей ветке сборщик восстановлен по интерфейсу установщика и проверкам упаковки. Оба исходных образа WSL остаются в LFS для совместимости. В нативные EXE они не входят.
