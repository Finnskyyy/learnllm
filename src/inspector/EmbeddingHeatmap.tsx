import { useEffect, useRef, useState } from 'react';
import type { ForwardTrace } from '../model.js';
import { inspectorCopy } from './copy.js';

interface EmbeddingHeatmapProps {
  trace: ForwardTrace;
  selectedPosition: number;
}

interface SelectedCell {
  row: number;
  column: number;
}

const CANVAS_WIDTH = 720;
const CANVAS_HEIGHT = 132;

function colorForValue(value: number, maximum: number): string {
  const amount = Math.min(1, Math.abs(value) / maximum);
  const neutral = [246, 244, 235];
  const endpoint = value < 0 ? [0, 114, 178] : [213, 94, 0];
  const channels = neutral.map((channel, index) =>
    Math.round(channel + ((endpoint[index] ?? channel) - channel) * amount));
  return `rgb(${channels[0]}, ${channels[1]}, ${channels[2]})`;
}

export function EmbeddingHeatmap({ trace, selectedPosition }: EmbeddingHeatmapProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [selectedCell, setSelectedCell] = useState<SelectedCell>({ row: 0, column: 0 });
  const width = trace.embeddings.columns;
  const rowOffset = selectedPosition * width;
  const rows = [
    trace.tokenEmbeddings.data.subarray(rowOffset, rowOffset + width),
    trace.positionEmbeddings.data.subarray(rowOffset, rowOffset + width),
    trace.embeddings.data.subarray(rowOffset, rowOffset + width),
  ];
  const allValues = rows.flatMap((row) => Array.from(row));
  const maximum = Math.max(0.000001, ...allValues.map((value) => Math.abs(value)));
  const cellValue = rows[selectedCell.row]?.[selectedCell.column] ?? 0;
  const tokenValue = rows[0]?.[selectedCell.column] ?? 0;
  const positionValue = rows[1]?.[selectedCell.column] ?? 0;
  const addedValue = rows[2]?.[selectedCell.column] ?? 0;
  const selectedRowName = inspectorCopy.embeddingRows[selectedCell.row] ?? inspectorCopy.embeddingRows[0];

  useEffect(() => {
    const canvas = canvasRef.current;
    const context = canvas?.getContext('2d');
    if (!canvas || !context) return;

    const pixelRatio = window.devicePixelRatio || 1;
    canvas.width = CANVAS_WIDTH * pixelRatio;
    canvas.height = CANVAS_HEIGHT * pixelRatio;
    context.scale(pixelRatio, pixelRatio);
    const cellWidth = CANVAS_WIDTH / width;
    const cellHeight = CANVAS_HEIGHT / rows.length;

    rows.forEach((row, rowIndex) => {
      Array.from(row).forEach((value, columnIndex) => {
        const x = columnIndex * cellWidth;
        const y = rowIndex * cellHeight;
        context.fillStyle = colorForValue(value, maximum);
        context.fillRect(x, y, cellWidth, cellHeight);
        context.strokeStyle = '#fffefa';
        context.lineWidth = 2;
        context.strokeRect(x + 1, y + 1, cellWidth - 2, cellHeight - 2);
      });
    });

    const selectedX = selectedCell.column * cellWidth;
    const selectedY = selectedCell.row * cellHeight;
    context.strokeStyle = '#172d3a';
    context.lineWidth = 3;
    context.strokeRect(selectedX + 2, selectedY + 2, cellWidth - 4, cellHeight - 4);
  }, [maximum, rows, selectedCell, width]);

  function selectCell(clientX: number, clientY: number) {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const bounds = canvas.getBoundingClientRect();
    const column = Math.max(0, Math.min(width - 1,
      Math.floor(((clientX - bounds.left) / bounds.width) * width)));
    const row = Math.max(0, Math.min(rows.length - 1,
      Math.floor(((clientY - bounds.top) / bounds.height) * rows.length)));
    setSelectedCell({ row, column });
  }

  function moveSelection(rowDelta: number, columnDelta: number) {
    setSelectedCell((current) => ({
      row: Math.max(0, Math.min(rows.length - 1, current.row + rowDelta)),
      column: Math.max(0, Math.min(width - 1, current.column + columnDelta)),
    }));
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
    moveSelection(move[0], move[1]);
  }

  return (
    <div className="embedding-inspection">
      <div className="embedding-heatmap-labels" aria-hidden="true">
        {inspectorCopy.embeddingRows.map((rowName) => <span key={rowName}>{rowName}</span>)}
      </div>
      <canvas
        aria-describedby="embedding-heatmap-help"
        aria-label={inspectorCopy.embeddingHeatmap}
        className="embedding-heatmap"
        onClick={(event) => selectCell(event.clientX, event.clientY)}
        onKeyDown={handleKeyDown}
        ref={canvasRef}
        role="application"
        tabIndex={0}
      />
      <p className="embedding-heatmap-help" id="embedding-heatmap-help">
        {inspectorCopy.heatmapHelp}
      </p>
      <div aria-label={inspectorCopy.heatmapColorScale} className="embedding-color-scale">
        <span>{inspectorCopy.negative}</span>
        <span className="embedding-color-gradient" aria-hidden="true" />
        <span>{inspectorCopy.zero}</span>
        <span>{inspectorCopy.positive}</span>
      </div>
      <div aria-live="polite" className="embedding-cell-readout">
        <span>{selectedRowName} · {inspectorCopy.dimensions} {selectedCell.column + 1}</span>
        <strong data-testid="embedding-cell-value">{cellValue.toFixed(10)}</strong>
      </div>
      <p aria-live="polite" className="embedding-column-equation" data-testid="embedding-column-equation">
        {inspectorCopy.embeddingColumnEquation(
          selectedCell.column + 1,
          tokenValue.toFixed(10),
          positionValue.toFixed(10),
          addedValue.toFixed(10),
        )}
      </p>
    </div>
  );
}
