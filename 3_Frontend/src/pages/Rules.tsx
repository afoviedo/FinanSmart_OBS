import { useQuery } from "@tanstack/react-query";

import Card from "../components/Card";
import api from "../services/apiClient";

type Rule = {
  id: number;
  name: string;
  description?: string;
  action: string;
  active: boolean;
};

const fetchRules = async (): Promise<Rule[]> => {
  const { data } = await api.get("/rules");
  return data;
};

const Rules = () => {
  const { data = [] } = useQuery({ queryKey: ["rules"], queryFn: fetchRules });

  return (
    <div className="space-y-6">
      <h1 className="font-poppins text-3xl text-finansmart-blue">Reglas de negocio</h1>
      <div className="grid gap-4">
        {data.map((rule) => (
          <Card key={rule.id} title={rule.name} subtitle={rule.description}>
            <p className="mt-4 text-sm">
              Acción: <span className="font-semibold">{rule.action}</span>
            </p>
            <p className={`text-sm mt-1 ${rule.active ? "text-finansmart-green" : "text-gray-500"}`}>
              {rule.active ? "Activa" : "Inactiva"}
            </p>
          </Card>
        ))}
      </div>
    </div>
  );
};

export default Rules;
