# 📦 Руководство по установке DataCode

Это руководство объясняет, как установить DataCode как глобальную команду в вашей системе.

## 🚀 Быстрая установка

### Автоматическая установка (Рекомендуется)

1. **Клонируйте репозиторий:**
   ```bash
   git clone https://github.com/igornet0/DataCode.git
   cd DataCode
   ```

2. **Запустите скрипт установки:**
   ```bash
   ./scripts/install.sh
   ```
   
   Или используя Make:
   ```bash
   make install
   ```

3. **Проверьте установку:**
   ```bash
   datacode --help
   ```

## 🔧 Ручная установка

### Требования
- **Rust** (1.70 или новее) - Установите с [rustup.rs](https://rustup.rs/)
- **Git** - Для клонирования репозитория

### Пошаговая установка

1. **Клонируйте и соберите:**
   ```bash
   git clone https://github.com/igornet0/DataCode.git
   cd DataCode
   cargo build --release
   ```

2. **Установите глобально:**
   ```bash
   cargo install --path . --force
   ```

3. **Проверьте установку:**
   ```bash
   datacode --version
   ```

## 🎯 Использование после установки

### Основные команды
```bash
# Запустить интерактивный REPL
datacode

# Выполнить файл DataCode
datacode filename.dc

# Показать справку
datacode --help

# Запустить демонстрацию
datacode --demo
```

### Пример использования
```bash
# Создайте простую программу DataCode
echo "print('Hello, DataCode!')" > hello.dc

# Выполните её
datacode hello.dc
```

## 🛠️ Настройка для разработки

Для разработки и тестирования:

```bash
# Клонируйте репозиторий
git clone https://github.com/igornet0/DataCode.git
cd DataCode

# Соберите в режиме отладки
make build

# Запустите тесты
make test

# Запустите REPL в режиме разработки
make run

# Запустите все примеры
make examples
```

## 🗑️ Удаление

### Используя скрипт удаления:
```bash
./scripts/uninstall.sh
```

### Или используя Make:
```bash
make uninstall
```

### Ручное удаление:
```bash
cargo uninstall data_code
```

## 🔍 Решение проблем

### Команда не найдена: datacode

**Проблема:** После установки команда `datacode` не распознается.

**Решение:** Добавьте директорию bin Cargo в ваш PATH:

```bash
# Добавьте в ваш профиль оболочки (~/.bashrc, ~/.zshrc, и т.д.)
export PATH="$HOME/.cargo/bin:$PATH"

# Перезагрузите оболочку
source ~/.bashrc  # или ~/.zshrc
```

### Отказано в доступе

**Проблема:** Отказано в доступе при запуске скрипта установки.

**Решение:** Сделайте скрипт исполняемым:
```bash
chmod +x scripts/install.sh
./scripts/install.sh
```

### Ошибка сборки

**Проблема:** Ошибки компиляции во время сборки.

**Решение:** 
1. Обновите Rust: `rustup update`
2. Очистите и пересоберите: `cargo clean && cargo build --release`
3. Проверьте версию Rust: `rustc --version` (должна быть 1.70+)

## 📁 Расположение файлов

После установки:
- **Исполняемый файл:** `~/.cargo/bin/datacode`
- **Исходный код:** Ваша клонированная директория
- **Примеры:** директория `examples/` в исходниках

## 🌍 Поддержка платформ

DataCode протестирован на:
- ✅ **macOS** (Intel & Apple Silicon)
- ✅ **Linux** (Ubuntu, Debian, CentOS, Arch)
- ✅ **Windows** (с WSL или нативно)

## 📚 Следующие шаги

После установки:

1. **Попробуйте примеры:**
   ```bash
   datacode examples/hello.dc
   datacode examples/functions.dc
   datacode examples/showcase.dc
   ```

2. **Запустите интерактивный REPL:**
   ```bash
   datacode
   ```

3. **Прочитайте документацию:**
   - [README.md](README.md) - Основная документация
   - [examples/](examples/) - Примеры программ
   - Введите `help` в REPL для справки по синтаксису

## 🆘 Получение помощи

- **В REPL:** Введите `help` для справки по синтаксису
- **В командной строке:** `datacode --help`
- **Проблемы:** [GitHub Issues](https://github.com/igornet0/DataCode/issues)
- **Документация:** [README.md](README.md)

---

**Приятного программирования с DataCode! 🧠✨**
