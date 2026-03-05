import { useParams } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";

import Card from "../components/Card";
import RiskTag from "../components/RiskTag";
import api from "../services/apiClient";

type Application = {
  id: number;
  applicant_id: number;
  amount_requested: number;
  term_months: number;
  income?: number;
  expenses?: number;
  product_type: string;
  status: string;
  risk_score?: number;
  risk_level?: "low" | "medium" | "high";
};

const fetchApplication = async (id: string): Promise<Application> => {
  const { data } = await api.get(`/applications/${id}`);
  return data;
};

const ApplicationDetail = () => {
  const { id = "" } = useParams();
  const { data } = useQuery({ queryKey: ["application", id], queryFn: () => fetchApplication(id), enabled: Boolean(id) });

  if (!data) {
    return <p>Cargando...</p>;
  }

  return (
    <div className="space-y-6">
      <h1 className="font-poppins text-3xl text-finansmart-blue">Solicitud #{data.id}</h1>
      <Card title="Detalle financiero">
        <div className="grid grid-cols-2 gap-4 mt-4">
          <div>
            <p className="text-sm text-gray-500">Monto solicitado</p>
            <p className="text-xl font-semibold">${Number(data.amount_requested).toLocaleString()}</p>
          </div>
          <div>
            <p className="text-sm text-gray-500">Plazo</p>
            <p className="text-xl font-semibold">{data.term_months} meses</p>
          </div>
          <div>
            <p className="text-sm text-gray-500">Ingreso declarado</p>
            <p className="text-xl font-semibold">${data.income ?? 0}</p>
          </div>
          <div>
            <p className="text-sm text-gray-500">Gastos</p>
            <p className="text-xl font-semibold">${data.expenses ?? 0}</p>
          </div>
        </div>
      </Card>
      <Card title="Resultado de scoring">
        <div className="flex items-center gap-4 mt-4">
          <p className="text-4xl font-semibold text-finansmart-green">{data.risk_score ?? "N/A"}</p>
          {data.risk_level && <RiskTag level={data.risk_level} />}
        </div>
      </Card>
    </div>
  );
};

export default ApplicationDetail;
