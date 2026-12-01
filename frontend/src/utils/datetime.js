/**
 * Время в интерфейсе: единое место, где решается, как читать и показывать
 * отметки времени, пришедшие от бэкенда.
 *
 * Проблема, которую это закрывает. В БД отметки лежат в UTC
 * (`datetime.utcnow()`), и FastAPI отдаёт их БЕЗ указания смещения —
 * «2026-11-30T05:46:54.332082». По спецификации JavaScript строка такого
 * вида, без «Z» и без «+07:00», читается `new Date(...)` как **локальное**
 * время. В результате прогон, запущенный в 12:46 по Новосибирску,
 * отображался как 05:46 — ровно на семь часов назад.
 *
 * Поэтому: отметку без смещения трактуем как UTC (дописываем «Z»), а
 * показываем в фиксированном поясе. Пояс именно фиксированный, а не
 * браузерный: запись о клиническом исследовании должна читаться одинаково
 * независимо от того, с какой машины на неё смотрят.
 */

/** UTC+7 круглый год, без переходов на летнее время. */
export const DISPLAY_TIME_ZONE = 'Asia/Novosibirsk';

/** Есть ли в строке указание смещения: «Z», «+07:00» или «-05:00». */
const hasOffset = (value) => /(?:Z|[+-]\d{2}:?\d{2})$/.test(value.trim());

/**
 * Отметка времени от бэкенда -> Date.
 *
 * Строка без смещения — это UTC, потому что бэкенд пишет `utcnow()`. Если
 * смещение уже указано, ничего не дописываем: строка самодостаточна.
 */
export const parseServerDate = (value) => {
  if (!value) return null;
  if (value instanceof Date) return value;
  const text = String(value).trim();
  const date = new Date(hasOffset(text) ? text : `${text}Z`);
  return Number.isNaN(date.getTime()) ? null : date;
};

/** Дата и время, по умолчанию «30.11.2026, 12:46». */
export const formatDateTime = (value, options = {}) => {
  const date = parseServerDate(value);
  if (!date) return '—';
  return date.toLocaleString('ru-RU', {
    timeZone: DISPLAY_TIME_ZONE,
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    ...options,
  });
};

/** То же с секундами — там, где важна точность до секунды. */
export const formatDateTimeWithSeconds = (value) =>
  formatDateTime(value, { second: '2-digit' });

/**
 * Для сортировки: число или 0.
 *
 * Отдельно от `parseServerDate`, чтобы сравнение не падало на пустой
 * отметке: строка без даты должна оказаться в конце, а не ломать сортировку.
 */
export const serverDateValue = (value) => {
  const date = parseServerDate(value);
  return date ? date.getTime() : 0;
};
