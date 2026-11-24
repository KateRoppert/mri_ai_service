/**
 * Проверка деперсонализации сформированного исследования (ПМИ, таблица 3).
 *
 * Кнопка, а не автозагрузка: проверка сканирует дерево заново, и запускать
 * её должен человек — в том числе член комиссии, на его глазах. Отчёт,
 * написанный тем же кодом, который снимал теги, был бы утверждением;
 * измерение по нажатию — доказательством.
 */
import { Alert, Button, Modal, Table, Tag, Tooltip, message } from 'antd';
import { SafetyCertificateOutlined } from '@ant-design/icons';
import { useState } from 'react';
import { getDeidentificationCheck } from '../services/api';

const COLUMNS = [
  { title: 'Тег', dataIndex: 'tag', key: 'tag', width: 110 },
  { title: 'Атрибут', dataIndex: 'name', key: 'name', width: 230 },
  {
    title: 'В исходных данных',
    dataIndex: 'source_with_value',
    key: 'source',
    align: 'right',
    width: 150,
    render: val => (val === null || val === undefined ? '—' : val),
  },
  {
    title: 'В сформированном исследовании',
    key: 'result',
    align: 'right',
    width: 220,
    render: (_, row) => {
      if (row.violations > 0) {
        return (
          <Tag color="error">
            персональные данные: {row.violations}
          </Tag>
        );
      }
      if (row.pseudonym_target && row.with_value > 0) {
        return <Tag color="blue">заменён на sub-XXX ({row.with_value})</Tag>;
      }
      if (row.with_value > 0) {
        return <Tag color="warning">непустой: {row.with_value}</Tag>;
      }
      return <Tag color="success">нет</Tag>;
    },
  },
  {
    title: 'Где смотреть',
    dataIndex: 'example_file',
    key: 'example',
    render: val => (val ? <span style={{ fontSize: 12 }}>{val}</span> : '—'),
  },
];

const DeidentificationCheck = ({ runId }) => {
  const [open, setOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [report, setReport] = useState(null);

  const runCheck = async () => {
    setLoading(true);
    try {
      const data = await getDeidentificationCheck(runId);
      setReport(data);
      setOpen(true);
    } catch (err) {
      const detail = err.response?.data?.detail;
      message.warning(detail || 'Не удалось выполнить проверку деперсонализации');
    } finally {
      setLoading(false);
    }
  };

  // Нарушения наверх: именно их ищут в первую очередь.
  const rows = (report?.tags || [])
    .map((t, i) => ({ ...t, key: i }))
    .sort((a, b) => b.violations - a.violations);

  const banner = () => {
    if (!report) return null;
    if (!report.checked) {
      return (
        <Alert
          type="info"
          showIcon
          message="Проверять нечего: сформированных DICOM-файлов не найдено"
          description="Этап приёма данных ещё не завершён. Это не означает, что проверка пройдена."
        />
      );
    }
    const scope = report.sampled
      ? `выборочно, по ${report.files_per_directory} файлу на каталог`
      : 'все файлы';
    if (report.violations_total === 0) {
      return (
        <Alert
          type="success"
          showIcon
          message="Персональных данных в сформированном исследовании не найдено"
          description={`Проверено файлов: ${report.files_checked} (${scope}). `
            + `Просмотрено атрибутов по DICOM PS3.15: ${report.tags.length}.`
            + (report.source_files_checked
              ? ` Для сравнения просмотрено исходных файлов: ${report.source_files_checked}.`
              : '')}
        />
      );
    }
    return (
      <Alert
        type="error"
        showIcon
        message={`Найдены персональные данные: ${report.violations_total} случаев`}
        description={`Проверено файлов: ${report.files_checked} (${scope}). `
          + 'Значения не показываются — только теги и файлы, где их искать.'}
      />
    );
  };

  return (
    <>
      <Tooltip title="Сканирует сформированное исследование заново и показывает, какие идентифицирующие атрибуты в нём остались">
        <Button
          icon={<SafetyCertificateOutlined />}
          onClick={runCheck}
          loading={loading}
          size="small"
        >
          Проверить деперсонализацию
        </Button>
      </Tooltip>

      <Modal
        title="Деперсонализация сформированного исследования"
        open={open}
        onCancel={() => setOpen(false)}
        width={1100}
        footer={null}
      >
        <div style={{ marginBottom: 16 }}>{banner()}</div>
        {report?.checked && (
          <Table
            columns={COLUMNS}
            dataSource={rows}
            size="small"
            bordered
            pagination={false}
            scroll={{ y: 420 }}
          />
        )}
      </Modal>
    </>
  );
};

export default DeidentificationCheck;
