import { useLearningLevel } from '../learning-level.js';
import { layerInspectorCopy, type ExplanationByLevel, type LayerStage } from './copy.js';

interface LayerStageSummaryProps {
  stage: LayerStage;
  layerNumber: 1 | 2;
  selectedCellLabel: string;
  selectedCellValue: string;
  attentionDetail?: ExplanationByLevel;
  residualOperands?: ExplanationByLevel;
  destination?: ExplanationByLevel;
  question?: string;
  stageExample?: string;
}

export function LayerStageSummary({
  stage,
  layerNumber,
  selectedCellLabel,
  selectedCellValue,
  attentionDetail,
  residualOperands,
  destination,
  question,
  stageExample,
}: LayerStageSummaryProps) {
  const { level } = useLearningLevel();
  const explanation = stage.explanation[level];

  return (
    <div className="layer-stage-summary">
      <h4 data-testid="layer-stage-title">{stage.label}</h4>
      <p className="layer-block-introduction" data-testid="layer-block-introduction">
        {layerInspectorCopy.blockIntroduction(layerNumber, level)}
      </p>
      {level === 'beginner' && question && <p data-testid="layer-stage-question">{question}</p>}
      <p data-testid="layer-stage-explanation">{explanation}</p>
      {level === 'beginner' && stageExample && <p data-testid="layer-stage-example">{stageExample}</p>}
      {residualOperands && <p data-testid="layer-stage-operands">{residualOperands[level]}</p>}
      {destination && <p data-testid="layer-stage-destination">{destination[level]}</p>}
      <p className="layer-stage-cell-context" data-testid="layer-stage-cell-context">
        {layerInspectorCopy.selectedHeatmapCell(selectedCellLabel, selectedCellValue)}
      </p>
      {attentionDetail && (
        <p data-testid="attention-stage-example">{attentionDetail[level]}</p>
      )}
    </div>
  );
}
