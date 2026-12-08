import { inspectorCopy } from './copy.js';

export type StationName = typeof inspectorCopy.stations[number];

interface StationNavigationProps {
  selectedStation: StationName;
  onSelectStation: (station: StationName) => void;
}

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
