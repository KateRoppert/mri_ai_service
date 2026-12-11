"""
Конфигурация backend приложения
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path
from typing import Optional


class Settings(BaseSettings):
    """Настройки приложения"""
    
    # Общие настройки
    app_name: str = "Brain Lesion Segmentation API"
    app_version: str = "1.0.0"
    debug: bool = False
    
    # Настройки сервера
    host: str = "0.0.0.0"
    port: int = 8000
    
    # CORS
    cors_origins: list[str] = ["http://localhost:3000", "http://localhost:5173"]

    # Проверка TLS-сертификата Kappa (KI-064). По умолчанию включена: замер
    # 21.10.2026 показал, что сертификат kappa.nsu.ru действующий (GlobalSign,
    # *.nsu.ru), и штатная проверка проходит. Отключение, KAPPA_TLS_VERIFY=false,
    # оставлено обходом для машины без набора корневых сертификатов, где иначе
    # отвалится вход — это явное решение, и backend/kappa_http.py пишет о нём
    # в лог. Создавать клиента для Kappa в обход kappa_http.kappa_client()
    # нельзя: именно так отключение и разошлось по 15 местам.
    kappa_tls_verify: bool = True
    
    # База данных
    # Путь внутри /app/backend/data — эта директория монтируется как volume
    # (не файл), поэтому Docker создаёт её на новой машине автоматически,
    # без риска подменить bind-mount отсутствующего файла директорией.
    database_url: str = f"sqlite:////app/backend/data/brain_lesion.db"
    
    # Host-absolute cache for Slicer (must be the same path in Docker and on the host).
    # Override with SLICER_CACHE_DIR in docker-compose.
    slicer_cache_dir: Path = Path(__file__).resolve().parent / "data" / "slicer_cache"
    
    # Pipeline
    pipeline_root: Path = Path(__file__).parent.parent.resolve()
    pipeline_config_template: str = "pipeline_config.yaml"
    default_output_dir: Path = Path.home() / "brain_lesion_results"
    
    # Лимиты
    max_upload_size_mb: int = 5000  # 5GB для DICOM данных
    
    # Порог простоя: запуск убивается, только если в его выходной папке
    # столько секунд не менялся ни один файл (KI-052). Не лимит на общую
    # длительность: тот считал папки на входе, а не сессии, и 2026-09-28
    # убил здоровый прогон 3 пациентов / 11 сессий МС посреди этапа 05.
    # Самый долгий «тихий» шаг сейчас — минуты (регистрация t2fl на 0.35 мм),
    # час — с большим запасом. Env: PIPELINE_STALL_TIMEOUT_SECONDS.
    pipeline_stall_timeout_seconds: int = 3600
    
    # Логирование
    log_level: str = "INFO"
    log_file: Optional[Path] = None
    
    # Отладка
    keep_runtime_configs: bool = False  # Если True, runtime конфиги не удаляются

    # Секреты СИГМА лежат в .env рядом с остальными. Без объявления Settings
    # отвергает файл целиком: соль тогда нельзя положить, не сломав запуск.
    # События читают их через окружение, не через этот объект.
    sigma_id_salt: Optional[str] = None
    sigma_app_id: Optional[str] = None
    sigma_secret_key: Optional[str] = None
    sigma_user_email: Optional[str] = None
    sigma_user_password: Optional[str] = None
    # UUID учётной записи в СИГМЕ. Объявлен явно: лишние ключи в .env
    # запрещены, и необъявленный ключ роняет бэкенд при старте.
    sigma_user_id: Optional[str] = None

    # Домашний каталог оператора для проводника на форме запуска. Читается
    # из окружения в fs_browser; объявлен здесь, потому что лишние ключи в
    # .env запрещены и необъявленный ключ роняет бэкенд при старте.
    fs_browser_home: Optional[str] = None
    
    # UI stage_number -> script number. Script 02 (metadata) is not a UI
    # row, so the seven StageExecution rows stay 1..7: 01→1, 03→2, 06→5.
    ui_stage_script: dict[int, int] = {
        1: 1,
        2: 3,
        3: 4,
        4: 5,
        5: 6,
        6: 7,
        7: 8,
    }

    # Названия этапов на русском
    stage_names_ru: dict[int, str] = {
        1: "Анонимизация и стандартизация",
        2: "Конвертация в NIfTI",
        3: "Оценка качества изображения",
        4: "Предобработка",
        5: "Сегментация",
        6: "Обратная трансформация",
        7: "Анатомическая локализация"
    }
    
    # Маппинг категорий качества
    quality_category_mapping: dict[str, str] = {
        "GOOD": "Хорошее",
        "ACCEPTABLE": "Приемлемое",
        "FAIR": "Приемлемое",
        "POOR": "Плохое",
        "BAD": "Плохое"
    }
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False
    )
    
    def get_stage_name_ru(self, stage_number: int) -> str:
        """Получить русское название этапа"""
        return self.stage_names_ru.get(stage_number, f"Этап {stage_number}")
    
    def get_quality_category_ru(self, category: str) -> str:
        """Получить русское название категории качества"""
        return self.quality_category_mapping.get(category.upper(), "Неизвестно")


# Создаём глобальный экземпляр настроек
settings = Settings()


def applicable_stage_numbers(lesion_type: str | None) -> list[int]:
    """UI stage numbers whose script is in this disease's pipeline_stages.

    The database always stores seven rows. Callers that draw or return the
    run drop the rows the disease does not run. An unknown type keeps all
    seven: hiding a stage we cannot identify would look like the run skipped it.
    """
    if not lesion_type:
        return list(range(1, 8))
    try:
        from utils.lesion_type_registry import pipeline_stages
        scripts = set(pipeline_stages(lesion_type))
    except KeyError:
        return list(range(1, 8))
    return [
        number for number, script in settings.ui_stage_script.items()
        if script in scripts
    ]


# Создаём директорию для результатов по умолчанию
settings.default_output_dir.mkdir(parents=True, exist_ok=True)