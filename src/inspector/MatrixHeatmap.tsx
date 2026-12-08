import { useEffect, useId, useRef, useState } from 'react';
import type { Matrix } from '../model.js';
import { formatEightDecimalNumber } from '../number-format.js';

interface MatrixHeatmapProps {
  matrix: Matrix;
  ariaLabel: string;
  rowName: string;
  columnName: string;
  helpText: string;
  onSelectionChange?: (cell: SelectedCell) => void;
  selectedCell?: SelectedCell;
}

interface SelectedCell {
  row: number;
  column: number;
}

const CANVAS_WIDTH = 720;

function colorForValue(value: number, maximum: number): string {
  if (!Number.isFinite(value)) return '#8d9991';
  const amount = Math.min(1, Math.abs(value) / maximum);
  const neutral = [246, 244, 235];
  const endpoint = value < 0 ? [0, 114, 178] : [213, 94, 0];
  const channels = neutral.map((channel, index) =>
    Math.round(channel + ((endpoint[index] ?? channel) - channel) * amount));
  return `rgb(${channels[0]}, ${channels[1]}, ${channels[2]})`;
}

export function MatrixHeatmap({
  matrix,
  ariaLabel,
  rowName,
  columnName,
  helpText,
  onSelectionChange,
  selectedCell: controlledSelectedCell,
}: MatrixHeatmapProps) {
  const helpId = useId();
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [internalSelectedCell, setInternalSelectedCell] = useState<SelectedCell>({ row: 0, column: 0 });
  const selectedCell = controlledSelectedCell ?? internalSelectedCell;
  const canvasHeight = Math.min(480, Math.max(120, matrix.rows * 8));
  const maximum = Math.max(
    0.000001,
    ...Array.from(matrix.data).filter(Number.isFinite).map((value) => Math.abs(value)),
  );
  const cellValue = matrix.data[selectedCell.row * matrix.columns + selectedCell.column] ?? 0;

  function draw() {
    const canvas = canvasRef.current;
    const context = canvas?.getContext('2d');
    if (!canvas || !context || matrix.rows === 0 || matrix.columns === 0) return;

    const pixelRatio = window.devicePixelRatio || 1;
    canvas.width = CANVAS_WIDTH * pixelRatio;
    canvas.height = canvasHeight * pixelRatio;
    context.scale(pixelRatio, pixelRatio);
    const cellWidth = CANVAS_WIDTH / matrix.columns;
    const cellHeight = canvasHeight / matrix.rows;

    for (let row = 0; row < matrix.rows; row += 1) {
      for (let column = 0; column < matrix.columns; column += 1) {
        const value = matrix.data[row * matrix.columns + column] ?? 0;
        const x = column * cellWidth;
        const y = row * cellHeight;
        context.fillStyle = colorForValue(value, maximum);
        context.fillRect(x, y, cellWidth, cellHeight);
        context.strokeStyle = '#fffefa';
        context.lineWidth = 1;
        context.strokeRect(x + 0.5, y + 0.5, cellWidth - 1, cellHeight - 1);
      }
    }

    const selectedX = selectedCell.column * cellWidth;
    const selectedY = selectedCell.row * cellHeight;
    context.strokeStyle = '#172d3a';
    context.lineWidth = 3;
    context.strokeRect(selectedX + 2, selectedY + 2, Math.max(1, cellWidth - 4), Math.max(1, cellHeight - 4));
  }

  useEffect(() => {
    draw();
  }, [matrix, canvasHeight, maximum, selectedCell]);

  useEffect(() => {
    setInternalSelectedCell((current) => ({
      row: Math.max(0, Math.min(matrix.rows - 1, current.row)),
      column: Math.max(0, Math.min(matrix.columns - 1, current.column)),
    }));
  }, [matrix.rows, matrix.columns]);

  useEffect(() => {
    if (!controlledSelectedCell) onSelectionChange?.(internalSelectedCell);
  }, [controlledSelectedCell, internalSelectedCell, onSelectionChange]);

  function updateSelection(next: SelectedCell) {
    if (controlledSelectedCell) onSelectionChange?.(next);
    else setInternalSelectedCell(next);
  }

  function selectCell(clientX: number, clientY: number) {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const bounds = canvas.getBoundingClientRect();
    const column = Math.max(0, Math.min(matrix.columns - 1,
      Math.floor(((clientX - bounds.left) / bounds.width) * matrix.columns)));
    const row = Math.max(0, Math.min(matrix.rows - 1,
      Math.floor(((clientY - bounds.top) / bounds.height) * matrix.rows)));
    updateSelection({ row, column });
  }

  function handleKeyDown(event: React.KeyboardEvent<HTMLCanvasElement>) {
    const moves: Record<string, [number, number]> = {
      ArrowLeft: [0, -1],
      ArrowRight: [0, 1],
      ArrowUp: [-1, 0],
      ArrowDown: [1, 0],
    };
    const move = moves[event.key];
    if (!move) return;
    event.preventDefault();
    updateSelection({
      row: Math.max(0, Math.min(matrix.rows - 1, selectedCell.row + move[0])),
      column: Math.max(0, Math.min(matrix.columns - 1, selectedCell.column + move[1])),
    });
  }

  return (
    <div className="matrix-inspection">
      <canvas
        aria-describedby={helpId}
        aria-label={ariaLabel}
        className="matrix-heatmap"
        onClick={(event) => selectCell(event.clientX, event.clientY)}
        onKeyDown={handleKeyDown}
        ref={canvasRef}
        role="application"
        tabIndex={0}
      />
      <div aria-live="polite" className="matrix-cell-readout">
        <span data-testid="layer-heatmap-cell-label">{rowName} {selectedCell.row + 1} · {columnName} {selectedCell.column + 1}</span>
        <strong data-testid="layer-heatmap-cell-value" data-value={String(cellValue)}>{formatEightDecimalNumber(cellValue)}</strong>
      </div>
      <p className="matrix-heatmap-help" id={helpId}>{helpText}</p>
    </div>
  );
}
