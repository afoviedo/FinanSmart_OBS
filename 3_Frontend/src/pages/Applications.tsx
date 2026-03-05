import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";

import Card from "../components/Card";
import RiskTag from "../components/RiskTag";
import api from "../services/apiClient";

type Application = {
  id: number;
  applicant_id: number;
  amount_requested: number;
  term_months: number;
  product_type: string;
  status: string;
  risk_level?: "low" | "medium" | "high";
  created_at: string;
};

const fetchApplications = async (): Promise<Application[]> => {
  const { data } = await api.get("/applications");
  return data;
};

const Applications = () => {
  const { data = [] } = useQuery({ queryKey: ["applications"], queryFn: fetchApplications });

  return (
    <div className="space-y-6">
      <h1 className="font-poppins text-3xl text-finansmart-blue">Solicitudes</h1>
      <Card>
        <div className="overflow-x-auto">
          <table className="min-w-full text-sm">
            <thead>
              <tr className="text-left text-gray-500 uppercase tracking-wide">
                <th className="py-3">ID</th>
                <th>Monto</th>
                <th>Plazo</th>
                <th>Producto</th>
                <th>Estado</th>
                <th>Riesgo</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {data.map((app) => (
                <tr key={app.id} className="border-t">
                  <td className="py-3">{app.id}</td>
                  <td>${Number(app.amount_requested).toLocaleString()}</td>
                  <td>{app.term_months} meses</td>
                  <td>{app.product_type}</td>
                  <td className="capitalize">{app.status}</td>
                  <td>{app.risk_level && <RiskTag level={app.risk_level} />}</td>
                  <td>
                    <Link to={`/applications/${app.id}`} className="text-finansmart-blue font-semibold">
                      Ver detalle
                    </Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
};

export default Applications;
