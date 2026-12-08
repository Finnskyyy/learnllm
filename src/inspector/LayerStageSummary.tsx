import { useLearningLevel } from '../learning-level.js';
import { layerInspectorCopy, type ExplanationByLevel, type LayerStage } from './copy.js';

interface LayerStageSummaryProps {
  stage: LayerStage;
  layerNumber: 1 | 2;
  selectedCellLabel: string;
  selectedCellValue: string;
  attentionDetail?: ExplanationByLevel;
}

export function LayerStageSummary({
  stage,
  layerNumber,
  selectedCellLabel,
  selectedCellValue,
  attentionDetail,
}: LayerStageSummaryProps) {
  const { level } = useLearningLevel();
  const explanation = typeof stage.explanation === 'string'
    ? stage.explanation
    : stage.explanation[level];

  return (
    <div className="layer-stage-summary">
      <h4 data-testid="layer-stage-title">{stage.label}</h4>
      <p className="layer-block-introduction" data-testid="layer-block-introduction">
        {layerInspectorCopy.blockIntroduction(layerNumber, level)}
      </p>
      <p data-testid="layer-stage-explanation">{explanation}</p>
      <p className="layer-stage-cell-context" data-testid="layer-stage-cell-context">
        {layerInspectorCopy.selectedHeatmapCell(selectedCellLabel, selectedCellValue)}
      </p>
      {attentionDetail && (
        <p data-testid="attention-stage-example">{attentionDetail[level]}</p>
      )}
    </div>
  );
}
