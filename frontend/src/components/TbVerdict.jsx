/**
 * Плашка вердикта классификации туберкулёза.
 *
 * Это вероятность класса, а не контур и не заключение врача: подпись
 * говорит об этом прямо. Слова «диагноз» здесь нет.
 */
import { Tag } from 'antd';

const LABEL = {
  tuberculosis: 'Туберкулёз',
  normal: 'Норма',
};

const asList = (classification) => {
  if (!classification) return [];
  return Array.isArray(classification) ? classification : [classification];
};

const TbVerdict = ({ classification, compact = false }) => {
  const items = asList(classification);
  if (items.length === 0) {
    return <span style={{ color: '#bbb' }}>—</span>;
  }

  return (
    <div>
      {items.map((item, index) => {
        const normal = item.label === 'normal';
        return (
          <div
            key={item.source_file || index}
            style={compact ? { lineHeight: 1.6 } : {
              marginBottom: 8,
              padding: '8px 12px',
              border: `1px solid ${normal ? '#b7eb8f' : '#ffbb96'}`,
              borderRadius: 6,
              background: normal ? '#f6ffed' : '#fff2e8',
            }}
          >
            <Tag color={normal ? 'green' : 'volcano'} style={{ marginRight: 8 }}>
              {LABEL[item.label] || item.label}
            </Tag>
            <span>
              вероятность {Number(item.probability).toFixed(3)}
              {item.threshold != null ? `, порог ${item.threshold}` : ''}
            </span>
            {!compact && (
              <div style={{ marginTop: 4, fontSize: 12, color: '#595959' }}>
                Вероятность классификации, не локализация поражения.
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
};

export default TbVerdict;
