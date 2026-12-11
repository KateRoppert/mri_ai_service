/**
 * Окно выбора папки для полей пути на форме запуска.
 *
 * Папки перечисляет сервер, а не браузер. Это не обходной манёвр:
 * нативное окно выбора не сообщает странице настоящий путь, а обработка
 * открывает папку сама. Перечисляет тот же процесс, который потом будет
 * читать данные, поэтому при работе с баргузином через проброс портов
 * видно содержимое баргузина, а не ноутбука.
 *
 * Строка пути вверху принимает ввод и вставку: до глубокого каталога не
 * надо добираться щелчками. Файлы показаны для ориентира — по ним видно,
 * что снимки на месте, — но выбрать можно только папку.
 */
import { useEffect, useState } from 'react';
import { Modal, Input, List, Button, Typography, Spin, Alert, Space } from 'antd';
import { FolderOutlined, FileOutlined, ArrowUpOutlined } from '@ant-design/icons';
import { listDirectories } from '../services/api';

const { Text } = Typography;

const message = (err) => err.response?.data?.detail || 'Не удалось открыть папку';

const DirectoryPicker = ({ open, title, initialPath, onCancel, onSelect }) => {
  const [listing, setListing] = useState(null);
  const [draft, setDraft] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  // Переход в папку. При ошибке прежний список остаётся на экране: иначе
  // одна опечатка в строке пути оставляла бы пустое окно без пути назад.
  const go = async (path) => {
    setLoading(true);
    setError('');
    try {
      const data = await listDirectories(path || '');
      setListing(data);
      setDraft(data.path || '');
    } catch (err) {
      setError(message(err));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (!open) return undefined;
    let cancelled = false;

    const start = async () => {
      setLoading(true);
      setError('');
      try {
        // Пустой путь отдаёт корни и подсказку, откуда открываться.
        let data = await listDirectories(initialPath || '');
        if (!initialPath && data.start) data = await listDirectories(data.start);
        if (cancelled) return;
        setListing(data);
        setDraft(data.path || '');
      } catch (err) {
        if (cancelled) return;
        setError(message(err));
        // Путь из поля мог устареть — открываем то, что точно есть.
        try {
          const roots = await listDirectories('');
          const data = roots.start ? await listDirectories(roots.start) : roots;
          if (!cancelled) {
            setListing(data);
            setDraft(data.path || '');
          }
        } catch {
          if (!cancelled) setListing(null);
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    };

    start();
    return () => { cancelled = true; };
  }, [open, initialPath]);

  const here = listing?.path || '';
  const parent = listing?.parent || '';

  return (
    <Modal
      open={open}
      title={title}
      onCancel={onCancel}
      width={680}
      destroyOnClose
      footer={[
        <Button key="cancel" onClick={onCancel}>Отмена</Button>,
        <Button
          key="choose"
          type="primary"
          // Корни — это не папка с данными, выбирать там нечего.
          disabled={!here}
          onClick={() => onSelect(here)}
        >
          Выбрать эту папку
        </Button>,
      ]}
    >
      <Space.Compact style={{ width: '100%', marginBottom: 12 }}>
        <Button
          icon={<ArrowUpOutlined />}
          disabled={!parent}
          onClick={() => go(parent)}
          title="На уровень выше"
        />
        <Input
          value={draft}
          placeholder="Введите или вставьте путь"
          onChange={(event) => setDraft(event.target.value)}
          onPressEnter={() => go(draft.trim())}
          allowClear
        />
        <Button onClick={() => go(draft.trim())}>Перейти</Button>
      </Space.Compact>

      {error && (
        <Alert type="error" showIcon message={error} style={{ marginBottom: 12 }} />
      )}

      <Spin spinning={loading}>
        <List
          size="small"
          style={{ maxHeight: 360, overflow: 'auto' }}
          locale={{ emptyText: 'Папка пуста' }}
          dataSource={listing?.entries || []}
          renderItem={(item) => (
            <List.Item
              // По умолчанию List.Item разносит содержимое по краям, и имя
              // уезжало вправо от иконки.
              style={{
                cursor: item.is_dir ? 'pointer' : 'default',
                justifyContent: 'flex-start',
              }}
              onClick={item.is_dir ? () => go(item.path) : undefined}
            >
              {item.is_dir
                ? <FolderOutlined style={{ marginRight: 8 }} />
                : <FileOutlined style={{ marginRight: 8, color: '#999' }} />}
              {item.is_dir
                ? <Text>{item.name}</Text>
                : <Text type="secondary">{item.name}</Text>}
            </List.Item>
          )}
        />
      </Spin>
    </Modal>
  );
};

export default DirectoryPicker;
