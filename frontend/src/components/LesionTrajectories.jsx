// frontend/src/components/LesionTrajectories.jsx
//
// Траектории очагов: строка — это ОЧАГ, колонка — сессия. Соседняя вкладка
// «Между сессиями» показывает то же самое по-другому: строка — пара сессий.
//
// Два метода считают по-разному и расходятся в вердиктах практически у
// каждого пациента. Расхождение не прячется: под таблицей показано, по
// скольким очагам методы сказали разное. Врачу не предлагается примирять два
// вердикта — ему сообщается, где метод решает иначе.
//
// Внутренняя механика (воксели, допуски, номера KI) в интерфейс не идёт — так
// же, как в подсказке `borderline` соседней вкладки.
import { useEffect, useState } from 'react';
import { Table, Spin, Alert, Tag, Space, Tooltip, Typography } from 'antd';
import { getLesionTracks } from '../services/api';

const { Text } = Typography;

// Событие очага в конкретной сессии.
const EVENT = {
  new: { label: 'новый', color: 'red' },
  growing: { label: 'растёт', color: 'volcano' },
  shrinking: { label: 'уменьшается', color: 'green' },
  stable: { label: 'стабилен', color: 'default' },
  // Первая сессия отрезка: сравнивать не с чем, «новый» был бы неправдой.
  baseline: { label: 'исходный', color: 'default' },
  disappeared: { label: 'исчез', color: 'blue' },
};

// Тренд по всей истории очага, а не по последней паре.
const TREND = {
  growing: { label: 'рост', color: 'volcano' },
  shrinking: { label: 'регресс', color: 'green' },
  stable: { label: 'без динамики', color: 'default' },
  resolved: { label: 'разрешился', color: 'blue' },
  single: { label: 'виден однажды', color: 'default' },
};

const ZONE_LABEL = {
  periventricular: 'Перивентрикулярная',
  juxtacortical: 'Юкстакортикальная',
  infratentorial: 'Инфратенториальная',
  deep_white_matter: 'Глубокое белое вещество',
};

// Зона берётся из ПОСЛЕДНЕЙ сессии, где очаг есть: это его текущая
// локализация, а не историческая. Ключ — номер очага из карты меток, тот же,
// по которому зоны считает сам отчёт McDonald.
const zoneOfTrack = (track, zonesBySession) => {
  const present = [...(track.points || [])].reverse()
    .find((p) => p.component_id !== null && p.component_id !== undefined);
  if (!present) return null;
  const zones = zonesBySession?.[present.session_id];
  return zones?.[String(present.component_id)] || null;
};

const LesionTrajectories = ({ patientId, lesionType = 'multiple_sclerosis',
                              runId = null, zonesBySession = null }) => {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      setLoading(true);
      setError(null);
      try {
        const result = await getLesionTracks(patientId, lesionType, runId);
        if (!cancelled) setData(result);
      } catch (err) {
        if (cancelled) return;
        // 404 — это «сравнивать не с чем» (одна сессия, нет размеченных
        // масок) или функциональность выключена. Это не ошибка, о которой
        // надо кричать красным.
        if (err.response?.status === 404) setData(null);
        else setError(err.response?.data?.detail || 'Не удалось загрузить траектории');
      } finally {
        if (!cancelled) setLoading(false);
      }
    };
    load();
    return () => { cancelled = true; };
  }, [patientId, lesionType, runId]);

  if (loading) return <Spin />;
  if (error) return <Alert type="error" showIcon message={error} />;

  const unreliable = data?.unreliable_pairs || [];

  // Предупреждение о несовмещённых снимках идёт ПЕРЕД пустым состоянием.
  // Иначе у пациента с четырьмя размеченными сессиями, где все пары
  // забракованы, врач читал бы «нужно не меньше двух сессий» — то есть «данных
  // нет» вместо «ваши снимки не совмещены». Второе действенно (перепрогнать
  // предобработку, проверить охват), первое нет.
  const misalignment = unreliable.length > 0 && (
    <Alert
      type="warning"
      showIcon
      style={{ marginBottom: 12 }}
      message={'Снимки соседних сессий не совмещены: '
        + `${unreliable.join(', ')}. `
        + 'Через такой перерыв траектория не прослеживается: очаг до и после '
        + 'него показан как два разных, а если перерыв пришёлся на последнюю '
        + 'сессию, её очаги в таблицу не попадут.'}
    />
  );

  if (!data || !(data.tracks || []).length) {
    return (
      <>
        {misalignment}
        <Alert
          type="info"
          showIcon
          message={unreliable.length > 0
            ? 'Траекторий нет: ни одну пару сессий не удалось сопоставить — '
              + 'снимки не совмещены между собой.'
            : 'Траекторий нет: для сравнения нужно не меньше двух сессий с '
              + 'готовой сегментацией.'}
        />
      </>
    );
  }

  const sessions = data.sessions || [];

  const columns = [
    {
      title: 'Очаг',
      dataIndex: 'track_id',
      key: 'track_id',
      fixed: 'left',
      width: 140,
      render: (value, row) => (
        <Space size={4}>
          <Text>{value.split('_').pop()}</Text>
          {row.needs_visual_check && (
            <Tooltip title={'Автоматическое сопоставление этого очага между '
              + 'сессиями ненадёжно: он заметно сместился или сильно изменился '
              + 'в объёме. Стоит оценить его самостоятельно.'}>
              <Tag color="purple">проверить</Tag>
            </Tooltip>
          )}
        </Space>
      ),
    },
    {
      title: 'Зона',
      dataIndex: 'zone',
      key: 'zone',
      width: 200,
      render: (zone) => (zone
        ? <Text>{ZONE_LABEL[zone] || zone}</Text>
        : <Text type="secondary">—</Text>),
    },
    ...sessions.map((session) => ({
      title: session.replace('ses-', 'Сессия '),
      key: session,
      align: 'right',
      width: 150,
      render: (_, row) => {
        const point = (row.points || []).find((p) => p.session_id === session);
        if (!point) return <Text type="secondary">—</Text>;
        const event = EVENT[point.event] || { label: point.event, color: 'default' };
        return (
          <Space direction="vertical" size={0} style={{ alignItems: 'flex-end' }}>
            <Text>{point.volume_mm3 === null ? '—' : `${point.volume_mm3} мм³`}</Text>
            <Tag color={event.color} style={{ marginInlineEnd: 0 }}>{event.label}</Tag>
          </Space>
        );
      },
    })),
    {
      title: 'Итог',
      dataIndex: 'overall_trend',
      key: 'overall_trend',
      fixed: 'right',
      width: 150,
      render: (value) => {
        const trend = TREND[value] || { label: value, color: 'default' };
        return <Tag color={trend.color}>{trend.label}</Tag>;
      },
    },
  ];

  const rows = (data.tracks || []).map((track) => ({
    ...track,
    key: track.track_id,
    zone: zoneOfTrack(track, zonesBySession),
  }));

  const conflicts = (data.divergence || [])
    .reduce((sum, pair) => sum + (pair.conflict_count || 0), 0);
  const refinements = (data.divergence || [])
    .reduce((sum, pair) => sum + (pair.new_category_count || 0), 0);

  return (
    <>
      {misalignment}

      <Table
        size="small"
        columns={columns}
        dataSource={rows}
        pagination={false}
        scroll={{ x: 'max-content' }}
      />

      {data.comparison_mode && (
        <div style={{ marginTop: 12 }}>
          <Space direction="vertical" size={2}>
            <Text type="secondary" style={{ fontSize: 12 }}>
              Очаги сопоставлены между сессиями по расстоянию между ними.
              Соседняя вкладка использует другой способ сопоставления, поэтому
              её выводы местами расходятся с этими.
            </Text>
            <Space size={8}>
              {conflicts > 0 && (
                <Tooltip title={'По этим очагам две вкладки дают разные выводы. '
                  + 'Какой способ сопоставления подходит лучше — вопрос к врачу, '
                  + 'поэтому мы показываем оба, а не выбираем за вас.'}>
                  <Tag color="orange">расходятся: {conflicts}</Tag>
                </Tooltip>
              )}
              {refinements > 0 && (
                <Tooltip title={'Соседняя вкладка не различает уменьшение очага '
                  + 'и называет такие очаги стабильными. Здесь уменьшение видно '
                  + 'отдельно — это уточнение, а не противоречие.'}>
                  <Tag color="green">уточнений: {refinements}</Tag>
                </Tooltip>
              )}
              {conflicts === 0 && refinements === 0 && (
                <Tag color="default">выводы вкладок совпадают</Tag>
              )}
            </Space>
          </Space>
        </div>
      )}
    </>
  );
};

export default LesionTrajectories;
