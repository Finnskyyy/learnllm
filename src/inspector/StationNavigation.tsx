import { inspectorCopy } from './copy.js';

export type StationName = typeof inspectorCopy.stations[number];

interface StationNavigationProps {
  selectedStation: StationName;
  onSelectStation: (station: StationName) => void;
}

const tourTargetByStation: Partial<Record<StationName, string>> = {
  Embeddings: 'input-embedding',
  'Layer 1': 'attention',
  Probabilities: 'probabilities-selection',
};

export function StationNavigation({
  selectedStation,
  onSelectStation,
}: StationNavigationProps) {
  return (
    <nav aria-label={inspectorCopy.stationNavigation} className="station-navigation">
      {inspectorCopy.stations.map((station) => (
        <button
          aria-pressed={station === selectedStation}
          className="station-link"
          data-tour-target={tourTargetByStation[station]}
          key={station}
          onClick={() => onSelectStation(station)}
          type="button"
        >
          {station}
        </button>
      ))}
    </nav>
  );
}
