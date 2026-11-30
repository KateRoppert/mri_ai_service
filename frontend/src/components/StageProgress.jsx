/**
 * Компонент для отображения прогресса одного этапа
 */
import { Progress, Space, Tag, Button, Tooltip } from 'antd';
import {
  CheckCircleOutlined,
  CloseCircleOutlined,
  SyncOutlined,
  ClockCircleOutlined,
  StopOutlined,
  FileTextOutlined,
  EyeOutlined,
  MedicineBoxOutlined,
  TeamOutlined
} from '@ant-design/icons';

const StageProgress = ({ stageNumber, stageName, status, progress, stats,
  displayNumber,
  onShowQualityReport, onShowVisualization, onShowClinicalReport, onShowIncompletePatients }) => {
  /**
   * Определяем цвет и иконку в зависимости от статуса
   */
  const getStatusConfig = () => {
    switch (status) {
      case 'completed':
        return {
          color: 'success',
          icon: <CheckCircleOutlined />,
          text: 'Завершён',
          progressStatus: 'success',
        };
      case 'running':
        return {
          color: 'processing',
          icon: <SyncOutlined spin />,
          text: 'Выполняется',
          progressStatus: 'active',
        };
      case 'failed':
        return {
          color: 'error',
          icon: <CloseCircleOutlined />,
          text: 'Ошибка',
          progressStatus: 'exception',
        };
      case 'stopped':
        // Interrupted by the operator, not a failure — it neither finished
        // nor broke, and must not keep spinning as though still running.
        return {
          color: 'warning',
          icon: <StopOutlined />,
          text: 'Прерван',
          progressStatus: 'normal',
        };
      case 'pending':
      default:
        return {
          color: 'default',
          icon: <ClockCircleOutlined />,
          text: 'Ожидание',
          progressStatus: 'normal',
        };
    }
  };

  const statusConfig = getStatusConfig();
  
  // Показываем кнопку отчёта только для 3-го этапа после завершения
  const showQualityButton = stageNumber === 3 && status === 'completed' && onShowQualityReport;
  
  // Кнопка снимка: у МРТ она на этапе обратной трансформации (номер 6),
  // у классификации — на этапе 5, который и есть результат. Номер для
  // подписи — позиция в списке, его передают отдельно.
  const showVisualizationButton = status === 'completed' && onShowVisualization
    && (stageNumber === 6 || stageNumber === 5);
  const showClinicalButton = (stageNumber === 6 || stageNumber === 7) && status === 'completed' && onShowClinicalReport;

  // Кнопка «Серии и модальности» — только для 1-го этапа после завершения
  const showIncompletePatientsButton = stageNumber === 1 && status === 'completed' && onShowIncompletePatients;

  const isFinished = status === 'completed';
  const counterHint = (() => {
    if (!stats) return '';
    if (!isFinished) {
      return `Этап идёт: готово сессий ${stats.complete_sessions}`
        + (stats.total_sessions ? ` из ${stats.total_sessions}.` : '.')
        + ' Число растёт, итог будет виден по завершении.';
    }
    const base = `Вошло сессий: ${stats.total_sessions}, вышло полными: `
      + `${stats.complete_sessions}.`;
    const verdict = stats.lost_sessions > 0
      ? ` Потеряно: ${stats.lost_sessions} — причины в «Потерях пайплайна».`
      : ' Ни одна сессия не потеряна.';
    // Честно про источник: у 07 и 08 своего отчёта нет, их итог считается
    // по файлам на диске.
    const source = stats.live ? ' Посчитано по файлам в каталоге этапа.' : '';
    return base + verdict + source;
  })();

  return (
    <div style={{ marginBottom: 16 }}>
      <Space style={{ width: '100%', marginBottom: 8, justifyContent: 'space-between' }}>
        <Space size="middle">
          <Tag color={statusConfig.color} icon={statusConfig.icon}>
            {statusConfig.text}
          </Tag>
          <strong>Этап {displayNumber ?? stageNumber}:</strong>
          <span>{stageName}</span>
          {/* Сколько сессий вошло в этап и сколько вышло полными. Цифры
              пишет валидатор внутри самого этапа, здесь только показ.
              Жёлтый — потеря, а не авария: неполный пациент законно не
              доходит до сегментации, и красить это как сбой значило бы
              приучить врача не смотреть на красное. */}
          {stats && (
            <Tooltip title={counterHint}>
              {/* Цвет зависит от СТАТУСА этапа, а не от того, откуда взято
                  число. Пока этап идёт — это прогресс, и красить его как
                  потерю нельзя: несделанное ещё не потеряно. Когда этап
                  завершён, число окончательное, даже если посчитано по
                  файлам: у этапов 07 и 08 отчёта валидатора нет вовсе. */}
              <Tag color={!isFinished
                ? 'default'
                : (stats.lost_sessions > 0 ? 'warning' : 'success')}>
                {stats.complete_sessions} / {stats.total_sessions || '—'}
              </Tag>
            </Tooltip>
          )}
        </Space>
        
        <Space>
          {/* Кнопка «Серии и модальности» */}
          {showIncompletePatientsButton && (
            <Button
              type="link"
              size="small"
              icon={<TeamOutlined />}
              onClick={onShowIncompletePatients}
            >
              Серии и модальности
            </Button>
          )}

          {/* Кнопка отчёта о качестве */}
          {showQualityButton && (
            <Button
              type="link"
              size="small"
              icon={<FileTextOutlined />}
              onClick={onShowQualityReport}
            >
              Просмотреть отчёт
            </Button>
          )}

          {showClinicalButton && stageNumber === 7 && (
            <Button
              type="link"
              size="small"
              icon={<MedicineBoxOutlined />}
              onClick={onShowClinicalReport}
            >
              Клинический отчёт
            </Button>
          )}
          
          {/* Кнопка визуализации */}
          {showVisualizationButton && (
            <Button
              type="primary"
              size="small"
              icon={<EyeOutlined />}
              onClick={onShowVisualization}
            >
              3D Визуализация
            </Button>
          )}
        </Space>
      </Space>
      
      <Progress
        percent={progress}
        status={statusConfig.progressStatus}
        strokeColor={
          status === 'completed' ? '#52c41a' :
          status === 'running' ? '#1890ff' :
          status === 'failed' ? '#ff4d4f' :
          status === 'stopped' ? '#faad14' : '#d9d9d9'
        }
      />
    </div>
  );
};

export default StageProgress;