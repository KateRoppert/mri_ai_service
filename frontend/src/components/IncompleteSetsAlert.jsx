/**
 * Плашка о неполных наборах модальностей (ПМИ, таблица 7).
 *
 * Шаг 3 требует, чтобы недостаточность предоставленных модальностей была
 * зафиксирована в отчёте. Она и фиксировалась — в отчёте этапа 01 и в
 * модалке «Серии и модальности», — но на странице прогона об этом не
 * говорилось ничего, и врачу надо было догадаться туда заглянуть.
 *
 * Отдельный случай — когда полных наборов не осталось вовсе: тогда
 * обработка останавливается на первом этапе, и об этом надо сказать прямо,
 * иначе прогон выглядит просто быстрым.
 */
import { Alert, Button, Space, Tag } from 'antd';
import { useEffect, useState } from 'react';
import { getIncompletePatients } from '../services/api';
import { protocolName } from '../constants/modalities';

const IncompleteSetsAlert = ({ runId, reloadKey, stageOneStats, onOpenDetails }) => {
  const [sessions, setSessions] = useState([]);

  useEffect(() => {
    if (!runId) return;
    let cancelled = false;
    getIncompletePatients(runId)
      .then((data) => {
        if (!cancelled) setSessions(data.sessions || []);
      })
      .catch(() => {
        if (!cancelled) setSessions([]);
      });
    return () => { cancelled = true; };
    // reloadKey меняется, когда этап 01 завершился: отчёт пишется в его
    // конце, а плашка монтируется раньше и при первом запросе получает
    // 404. Без перезапроса она не появилась бы именно в том сценарии,
    // ради которого нужна, — когда за прогоном смотрят с начала.
  }, [runId, reloadKey]);

  const incomplete = sessions.filter((s) => s.review_reason === 'incomplete');
  if (incomplete.length === 0) return null;

  // Чего именно не хватает и скольким сессиям — это и есть «зафиксированная
  // недостаточность», которую ждёт протокол.
  const tally = {};
  incomplete.forEach((s) => {
    (s.missing || []).forEach((m) => { tally[m] = (tally[m] || 0) + 1; });
  });
  const missingTags = Object.entries(tally)
    .sort((a, b) => b[1] - a[1])
    .map(([modality, count]) => (
      <Tag key={modality} color="orange">
        {protocolName(modality)} — нет у {count}
      </Tag>
    ));

  // Ни одного полного набора: пайплайн остановился на первом этапе.
  const nothingSurvived = stageOneStats
    && stageOneStats.total_sessions > 0
    && stageOneStats.complete_sessions === 0;

  return (
    <Alert
      type={nothingSurvived ? 'error' : 'warning'}
      showIcon
      style={{ marginBottom: 16 }}
      message={nothingSurvived
        ? 'Обработка остановлена на первом этапе: ни одного полного набора модальностей'
        : `Неполные наборы модальностей: ${incomplete.length}`}
      description={(
        <Space direction="vertical" size={8} style={{ width: '100%' }}>
          <Space size={4} wrap>{missingTags}</Space>
          {nothingSurvived && (
            <span>
              Дальше обрабатывать нечего, поэтому следующие этапы не запускались.
            </span>
          )}
          {onOpenDetails && (
            <Button size="small" onClick={onOpenDetails}>
              Открыть «Серии и модальности»
            </Button>
          )}
        </Space>
      )}
    />
  );
};

export default IncompleteSetsAlert;
