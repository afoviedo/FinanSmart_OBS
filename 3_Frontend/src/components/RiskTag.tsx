type Level = "low" | "medium" | "high";

const colors: Record<Level, string> = {
  low: "bg-finansmart-lime text-finansmart-blue",
  medium: "bg-yellow-200 text-yellow-900",
  high: "bg-finansmart-riskred text-white",
};

const RiskTag = ({ level }: { level: Level }) => (
  <span className={`px-3 py-1 rounded-full text-xs font-semibold ${colors[level]}`}>{level.toUpperCase()}</span>
);

export default RiskTag;
