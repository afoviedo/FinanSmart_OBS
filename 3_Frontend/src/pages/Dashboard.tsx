import Card from "../components/Card";
import RiskTag from "../components/RiskTag";

const Dashboard = () => {
  const metrics = [
    { title: "Pendientes", value: 24 },
    { title: "Aprobadas", value: 58 },
    { title: "Rechazadas", value: 14 },
    { title: "En revisión", value: 6 },
  ];

  const riskDistribution = [
    { level: "low" as const, percentage: 55 },
    { level: "medium" as const, percentage: 32 },
    { level: "high" as const, percentage: 13 },
  ];

  return (
    <div className="space-y-8">
      <h1 className="font-poppins text-3xl text-finansmart-blue">Dashboard</h1>
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        {metrics.map((item) => (
          <Card key={item.title} title={item.title}>
            <p className="text-3xl font-semibold text-finansmart-green mt-2">{item.value}</p>
          </Card>
        ))}
      </div>
      <Card title="Distribución de riesgo">
        <div className="flex gap-4 mt-4">
          {riskDistribution.map((item) => (
            <div key={item.level} className="flex items-center gap-2">
              <RiskTag level={item.level} />
              <p className="text-xl font-semibold">{item.percentage}%</p>
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
};

export default Dashboard;
