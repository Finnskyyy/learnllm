import { useCallback, useEffect, useState } from 'react';
import { MODEL_DIMENSIONS, type Matrix, type Tensor3D, type TransformerLayerTrace } from '../model.js';
import { formatEightDecimalNumber } from '../number-format.js';
import { layerInspectorCopy, type AttentionSelection, type ExplanationByLevel } from './copy.js';
import { LayerStageSummary } from './LayerStageSummary.js';
import { MatrixHeatmap } from './MatrixHeatmap.js';

interface LayerInspectorProps {
  layer: TransformerLayerTrace;
  blockInput: Matrix;
  selectedPosition: number;
  onSelectPosition: (position: number) => void;
  layerNumber: 1 | 2;
}

type LayerStageId = typeof layerInspectorCopy.stages[number]['id'];

function scoresForHead(scores: Tensor3D, head: number): Matrix {
  const length = scores.queries * scores.keys;
  const offset = head * length;
  return {
    rows: scores.queries,
    columns: scores.keys,
    data: scores.data.subarray(offset, offset + length),
  };
}

function productsForQuery(
  products: TransformerLayerTrace['attentionProducts'],
  head: number,
  query: number,
): Matrix {
  const offset = ((head * products.queries + query) * products.keys) * products.components;
  return {
    rows: products.keys,
    columns: products.components,
    data: products.data.subarray(offset, offset + products.keys * products.components),
  };
}

function rowPreview(matrix: Matrix, row: number): string {
  const values = Array.from({ length: Math.min(4, matrix.columns) }, (_, column) =>
    formatEightDecimalNumber(matrix.data[row * matrix.columns + column] ?? 0));
  return `${values.join(', ')}${matrix.columns > values.length ? ', …' : ''}`;
}

export function LayerInspector({ layer, blockInput, selectedPosition, onSelectPosition, layerNumber }: LayerInspectorProps) {
  const [selectedStageId, setSelectedStageId] = useState<LayerStageId>('normalized-attention');
  const [attentionSelection, setAttentionSelection] = useState<AttentionSelection>({
    head: 0,
    query: selectedPosition,
    key: 0,
  });
  const [heatmapCell, setHeatmapCell] = useState({ row: selectedPosition, column: 0 });
  const contextLength = layer.normalizedAttention.rows;
  const axes = layerInspectorCopy.matrixAxes;
  const head = attentionSelection.head;
  const query = Math.max(0, Math.min(contextLength - 1, attentionSelection.query));
  const key = Math.max(0, Math.min(contextLength - 1, attentionSelection.key));
  const stage = layerInspectorCopy.stages.find(({ id }) => id === selectedStageId)
    ?? layerInspectorCopy.stages[0]!;
  const usesQueryKeyAxes = ['raw-scores', 'scaled-scores', 'masked-scores', 'attention-weights']
    .includes(selectedStageId);
  const usesContextPositionRows = !usesQueryKeyAxes && selectedStageId !== 'query-key-products';

  useEffect(() => {
    setAttentionSelection((current) => ({
      ...current,
      query: Math.max(0, Math.min(contextLength - 1, selectedPosition)),
      key: Math.max(0, Math.min(contextLength - 1, current.key)),
    }));
  }, [contextLength, selectedPosition]);

  useEffect(() => {
    if (!usesContextPositionRows) return;
    setHeatmapCell((current) => ({
      ...current,
      row: Math.max(0, Math.min(contextLength - 1, selectedPosition)),
    }));
  }, [contextLength, selectedPosition, usesContextPositionRows]);

  function stageMatrix(): { matrix: Matrix; rowName: string; columnName: string } {
    switch (selectedStageId) {
      case 'normalized-attention':
        return { matrix: layer.normalizedAttention, rowName: axes.contextPosition, columnName: axes.dimension };
      case 'query':
        return { matrix: layer.query, rowName: axes.contextPosition, columnName: axes.queryDimension };
      case 'key':
        return { matrix: layer.key, rowName: axes.contextPosition, columnName: axes.keyDimension };
      case 'value':
        return { matrix: layer.value, rowName: axes.contextPosition, columnName: axes.valueDimension };
      case 'query-key-products':
        return {
          matrix: productsForQuery(layer.attentionProducts, head, query),
          rowName: axes.keyPosition,
          columnName: axes.headComponent,
        };
      case 'raw-scores':
        return { matrix: scoresForHead(layer.attentionRawScores, head), rowName: axes.queryPosition, columnName: axes.keyPosition };
      case 'scaled-scores':
        return { matrix: scoresForHead(layer.attentionScaledScores, head), rowName: axes.queryPosition, columnName: axes.keyPosition };
      case 'masked-scores':
        return { matrix: scoresForHead(layer.attentionScores, head), rowName: axes.queryPosition, columnName: axes.keyPosition };
      case 'attention-weights':
        return { matrix: scoresForHead(layer.attentionWeights, head), rowName: axes.queryPosition, columnName: axes.keyPosition };
      case 'attended-heads':
        return { matrix: layer.attendedHeads, rowName: axes.contextPosition, columnName: axes.headOutputDimension };
      case 'attention-projection':
        return { matrix: layer.attentionProjection, rowName: axes.contextPosition, columnName: axes.dimension };
      case 'attention-residual':
        return { matrix: layer.afterAttentionResidual, rowName: axes.contextPosition, columnName: axes.dimension };
      case 'normalized-mlp':
        return { matrix: layer.normalizedMlp, rowName: axes.contextPosition, columnName: axes.dimension };
      case 'mlp-pre-activation':
        return { matrix: layer.mlpPreActivation, rowName: axes.contextPosition, columnName: axes.feedForwardUnit };
      case 'mlp-activation':
        return { matrix: layer.mlpActivation, rowName: axes.contextPosition, columnName: axes.feedForwardUnit };
      case 'mlp-projection':
        return { matrix: layer.mlpProjection, rowName: axes.contextPosition, columnName: axes.dimension };
      case 'layer-output':
        return { matrix: layer.output, rowName: axes.contextPosition, columnName: axes.dimension };
    }
  }

  const selectedMatrix = stageMatrix();
  const attentionMatrixSelection = usesQueryKeyAxes
    ? { row: query, column: key }
    : undefined;
  const selectedHeatmapCell = attentionMatrixSelection ?? heatmapCell;
  const width = MODEL_DIMENSIONS.width;
  const headWidth = MODEL_DIMENSIONS.headWidth;
  const headOffset = head * headWidth;
  const queryOffset = query * width + headOffset;
  const keyOffset = key * width + headOffset;
  const scoreIndex = (head * contextLength + query) * contextLength + key;
  const queryValues = Array.from({ length: headWidth }, (_, component) =>
    layer.query.data[queryOffset + component] ?? 0);
  const keyValues = Array.from({ length: headWidth }, (_, component) =>
    layer.key.data[keyOffset + component] ?? 0);
  const products = Array.from({ length: headWidth }, (_, component) => {
    const index = scoreIndex * headWidth + component;
    return layer.attentionProducts.data[index] ?? 0;
  });
  const rawScore = layer.attentionRawScores.data[scoreIndex] ?? 0;
  const scaledScore = layer.attentionScaledScores.data[scoreIndex] ?? 0;
  const maskedScore = layer.attentionScores.data[scoreIndex] ?? 0;
  const attentionWeight = layer.attentionWeights.data[scoreIndex] ?? 0;
  const allowed = key <= query;
  const clampedCellRow = Math.max(0, Math.min(selectedMatrix.matrix.rows - 1, selectedHeatmapCell.row));
  const clampedCellColumn = Math.max(0, Math.min(selectedMatrix.matrix.columns - 1, selectedHeatmapCell.column));
  const matrixSelection = attentionMatrixSelection ?? (usesContextPositionRows
    ? { row: clampedCellRow, column: clampedCellColumn }
    : undefined);
  const selectedCellLabel = `${selectedMatrix.rowName} ${clampedCellRow + 1} · ${selectedMatrix.columnName} ${clampedCellColumn + 1}`;
  const selectedCellValue = formatEightDecimalNumber(
    selectedMatrix.matrix.data[clampedCellRow * selectedMatrix.matrix.columns + clampedCellColumn] ?? 0,
  );
  const selectedCellOffset = clampedCellRow * selectedMatrix.matrix.columns + clampedCellColumn;
  const selectedHead = Math.floor(clampedCellColumn / headWidth);
  const selectedComponent = clampedCellColumn % headWidth;
  const componentProducts = products.map((product, component) =>
    `${formatEightDecimalNumber(queryValues[component] ?? 0)} × ${formatEightDecimalNumber(keyValues[component] ?? 0)} = ${formatEightDecimalNumber(product)}`,
  ).join('; ');
  const onHeatmapSelectionChange = useCallback((cell: { row: number; column: number }) => {
    if (usesQueryKeyAxes) {
      setAttentionSelection((current) => ({ ...current, query: cell.row, key: cell.column }));
    } else {
      setHeatmapCell(cell);
      if (usesContextPositionRows) onSelectPosition(cell.row);
    }
  }, [onSelectPosition, usesContextPositionRows, usesQueryKeyAxes]);
  let attentionDetail: ExplanationByLevel | undefined;
  if (selectedStageId === 'normalized-attention') {
    attentionDetail = layerInspectorCopy.attentionStageExamples.normalization(
      selectedCellLabel,
      formatEightDecimalNumber(blockInput.data[selectedCellOffset] ?? 0),
      selectedCellValue,
    );
  } else if (selectedStageId === 'query') {
    attentionDetail = layerInspectorCopy.attentionStageExamples.query(
      selectedCellLabel,
      selectedHead + 1,
      selectedComponent + 1,
      selectedCellValue,
    );
  } else if (selectedStageId === 'key') {
    attentionDetail = layerInspectorCopy.attentionStageExamples.key(
      selectedCellLabel,
      selectedHead + 1,
      selectedComponent + 1,
      selectedCellValue,
    );
  } else if (selectedStageId === 'value') {
    attentionDetail = layerInspectorCopy.attentionStageExamples.value(
      selectedCellLabel,
      selectedHead + 1,
      selectedComponent + 1,
      selectedCellValue,
    );
  } else if (selectedStageId === 'attended-heads') {
    const attendedIndex = clampedCellRow * width + clampedCellColumn;
    const attendedWeightIndex = (selectedHead * contextLength + clampedCellRow) * contextLength + key;
    const attendedValueIndex = key * width + selectedHead * headWidth + selectedComponent;
    const attendedWeight = layer.attentionWeights.data[attendedWeightIndex] ?? 0;
    const attendedValue = layer.value.data[attendedValueIndex] ?? 0;
    attentionDetail = layerInspectorCopy.attentionStageExamples.attendedHead(
      selectedCellLabel,
      selectedHead + 1,
      selectedComponent + 1,
      key + 1,
      formatEightDecimalNumber(attendedWeight),
      formatEightDecimalNumber(attendedValue),
      formatEightDecimalNumber(attendedWeight * attendedValue),
      formatEightDecimalNumber(layer.attendedHeads.data[attendedIndex] ?? 0),
      key <= clampedCellRow,
    );
  } else if (selectedStageId === 'query-key-products') {
    attentionDetail = layerInspectorCopy.attentionArithmetic.componentProducts(
      attentionSelection,
      componentProducts,
      formatEightDecimalNumber(rawScore),
      formatEightDecimalNumber(scaledScore),
      allowed,
      formatEightDecimalNumber(attentionWeight),
    );
  } else if (selectedStageId === 'raw-scores') {
    attentionDetail = layerInspectorCopy.attentionArithmetic.rawScore(
      attentionSelection,
      componentProducts,
      formatEightDecimalNumber(rawScore),
    );
  } else if (selectedStageId === 'scaled-scores') {
    attentionDetail = layerInspectorCopy.attentionArithmetic.scaledScore(
      attentionSelection,
      formatEightDecimalNumber(rawScore),
      formatEightDecimalNumber(scaledScore),
    );
  } else if (selectedStageId === 'masked-scores') {
    attentionDetail = layerInspectorCopy.attentionArithmetic.maskedScore(
      attentionSelection,
      formatEightDecimalNumber(scaledScore),
      allowed,
      formatEightDecimalNumber(maskedScore),
      formatEightDecimalNumber(attentionWeight),
    );
  } else if (selectedStageId === 'attention-weights') {
    attentionDetail = layerInspectorCopy.attentionArithmetic.attentionWeight(
      attentionSelection,
      formatEightDecimalNumber(maskedScore),
      allowed,
      formatEightDecimalNumber(attentionWeight),
    );
  }
  const residualOperands = selectedStageId === 'attention-residual'
    ? layerInspectorCopy.residualOperands(
      'attention',
      clampedCellRow + 1,
      clampedCellColumn + 1,
      formatEightDecimalNumber(blockInput.data[selectedCellOffset] ?? 0),
      formatEightDecimalNumber(layer.attentionProjection.data[selectedCellOffset] ?? 0),
      formatEightDecimalNumber(layer.afterAttentionResidual.data[selectedCellOffset] ?? 0),
    )
    : selectedStageId === 'layer-output'
      ? layerInspectorCopy.residualOperands(
        'feed-forward',
        clampedCellRow + 1,
        clampedCellColumn + 1,
        formatEightDecimalNumber(layer.afterAttentionResidual.data[selectedCellOffset] ?? 0),
        formatEightDecimalNumber(layer.mlpProjection.data[selectedCellOffset] ?? 0),
        formatEightDecimalNumber(layer.output.data[selectedCellOffset] ?? 0),
      )
      : undefined;
  const destination = selectedStageId === 'layer-output'
    ? {
      beginner: layerInspectorCopy.layerOutputDestination(layerNumber, 'beginner'),
      advanced: layerInspectorCopy.layerOutputDestination(layerNumber, 'advanced'),
    }
    : undefined;
  let stageExample: string | undefined;
  switch (selectedStageId) {
    case 'attention-projection':
      stageExample = layerInspectorCopy.stageExamples.attentionProjection(
        clampedCellRow + 1,
        clampedCellColumn + 1,
        rowPreview(layer.attendedHeads, clampedCellRow),
        selectedCellValue,
      );
      break;
    case 'normalized-mlp':
      stageExample = layerInspectorCopy.stageExamples.normalizedMlp(
        clampedCellRow + 1,
        clampedCellColumn + 1,
        formatEightDecimalNumber(layer.afterAttentionResidual.data[selectedCellOffset] ?? 0),
        selectedCellValue,
      );
      break;
    case 'mlp-pre-activation':
      stageExample = layerInspectorCopy.stageExamples.mlpPreActivation(
        clampedCellRow + 1,
        clampedCellColumn + 1,
        rowPreview(layer.normalizedMlp, clampedCellRow),
        selectedCellValue,
      );
      break;
    case 'mlp-activation':
      stageExample = layerInspectorCopy.stageExamples.mlpActivation(
        clampedCellRow + 1,
        clampedCellColumn + 1,
        formatEightDecimalNumber(layer.mlpPreActivation.data[selectedCellOffset] ?? 0),
        selectedCellValue,
      );
      break;
    case 'mlp-projection':
      stageExample = layerInspectorCopy.stageExamples.mlpProjection(
        clampedCellRow + 1,
        clampedCellColumn + 1,
        rowPreview(layer.mlpActivation, clampedCellRow),
        selectedCellValue,
      );
      break;
    default:
      stageExample = undefined;
  }
  const question = layerInspectorCopy.stageQuestions[selectedStageId];

  return (
    <section aria-label={layerInspectorCopy.region} className="layer-inspector">
      <label className="layer-control">
        {layerInspectorCopy.computationStep}
        <select
          aria-label={layerInspectorCopy.computationStep}
          onChange={(event) => setSelectedStageId(event.target.value as LayerStageId)}
          value={selectedStageId}
        >
          {layerInspectorCopy.stages.map((option) => (
            <option key={option.id} value={option.id}>{option.label}</option>
          ))}
        </select>
      </label>

      <LayerStageSummary
        attentionDetail={attentionDetail}
        layerNumber={layerNumber}
        residualOperands={residualOperands}
        destination={destination}
        question={question}
        stageExample={stageExample}
        selectedCellLabel={selectedCellLabel}
        selectedCellValue={selectedCellValue}
        stage={stage}
      />

      <MatrixHeatmap
        ariaLabel={layerInspectorCopy.valueHeatmap}
        columnName={selectedMatrix.columnName}
        helpText={layerInspectorCopy.heatmapHelp}
        key={usesQueryKeyAxes ? selectedStageId : `${selectedStageId}-${head}-${query}`}
        matrix={selectedMatrix.matrix}
        onSelectionChange={onHeatmapSelectionChange}
        rowName={selectedMatrix.rowName}
        selectedCell={matrixSelection}
      />

      <section aria-label={layerInspectorCopy.arithmeticTitle} className="attention-arithmetic">
        <div className="attention-arithmetic-heading">
          <div>
            <h4>{layerInspectorCopy.arithmeticTitle}</h4>
            <p>{layerInspectorCopy.arithmeticHelp}</p>
          </div>
          <div className="attention-arithmetic-controls">
            <label className="layer-control">
              {layerInspectorCopy.attentionHead}
              <select aria-label={layerInspectorCopy.attentionHead} onChange={(event) => setAttentionSelection((current) => ({ ...current, head: Number(event.target.value) }))} value={head}>
                {Array.from({ length: MODEL_DIMENSIONS.headCount }, (_, index) => (
                  <option key={index} value={index}>{layerInspectorCopy.head(index + 1)}</option>
                ))}
              </select>
            </label>
            <label className="layer-control">
              {layerInspectorCopy.queryPosition}
              <select aria-label={layerInspectorCopy.queryPosition} onChange={(event) => setAttentionSelection((current) => ({ ...current, query: Number(event.target.value) }))} value={query}>
                {Array.from({ length: contextLength }, (_, index) => (
                  <option key={index} value={index}>{index + 1}</option>
                ))}
              </select>
            </label>
            <label className="layer-control">
              {layerInspectorCopy.keyPosition}
              <select aria-label={layerInspectorCopy.keyPosition} onChange={(event) => setAttentionSelection((current) => ({ ...current, key: Number(event.target.value) }))} value={key}>
                {Array.from({ length: contextLength }, (_, index) => (
                  <option key={index} value={index}>{index + 1}</option>
                ))}
              </select>
            </label>
          </div>
        </div>

        <ol aria-label={layerInspectorCopy.componentList} className="attention-component-list">
          {products.map((product, component) => (
            <li key={component}>
              <span>{layerInspectorCopy.component(component + 1)}</span>
              <code aria-label={layerInspectorCopy.queryComponent(component + 1)} data-testid="attention-query-component">
                {formatEightDecimalNumber(queryValues[component] ?? 0)}
              </code>
              <span>×</span>
              <code aria-label={layerInspectorCopy.keyComponent(component + 1)} data-testid="attention-key-component">
                {formatEightDecimalNumber(keyValues[component] ?? 0)}
              </code>
              <span>=</span>
              <code aria-label={layerInspectorCopy.productComponent(component + 1)} data-testid="attention-product-component">
                {formatEightDecimalNumber(product)}
              </code>
            </li>
          ))}
        </ol>

        <div className="attention-score-steps">
          <div>
            <h5>{layerInspectorCopy.rawSum}</h5>
            <p>{layerInspectorCopy.rawSumExplanation}</p>
            <strong data-testid="attention-raw-score">{formatEightDecimalNumber(rawScore)}</strong>
          </div>
          <div>
            <h5>{layerInspectorCopy.scale}</h5>
            <p>{layerInspectorCopy.scaleExplanation(headWidth, Math.sqrt(headWidth))}</p>
            <strong>
              <span data-testid="attention-scale-factor">{layerInspectorCopy.scaleExpression(headWidth, formatEightDecimalNumber(1 / Math.sqrt(headWidth)))}</span>
              {' · '}
              <span data-testid="attention-scaled-score">{formatEightDecimalNumber(scaledScore)}</span>
            </strong>
          </div>
          <div>
            <h5>{layerInspectorCopy.causalMask}</h5>
            <p>{layerInspectorCopy.causalMaskExplanation}</p>
            <strong data-testid="attention-mask-status">{allowed ? layerInspectorCopy.allowedPosition : layerInspectorCopy.maskedPosition}</strong>
            <strong data-testid="attention-final-score">{formatEightDecimalNumber(maskedScore)}</strong>
          </div>
          <div>
            <h5>{layerInspectorCopy.attentionWeight}</h5>
            <p>{layerInspectorCopy.attentionWeightExplanation}</p>
            <strong data-testid="attention-probability">{formatEightDecimalNumber(attentionWeight)}</strong>
          </div>
        </div>
      </section>
    </section>
  );
}
