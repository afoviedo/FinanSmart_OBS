import { FormEvent, useState } from "react";

import api from "../services/apiClient";
import Button from "../components/Button";
import { useAuth } from "../hooks/useAuth";

const Login = () => {
  const { login } = useAuth();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const formData = new URLSearchParams();
      formData.append("username", email);
      formData.append("password", password);
      formData.append("grant_type", "password");
      const { data } = await api.post("/auth/login", formData);
      login(data.access_token);
    } catch (err) {
      setError("Credenciales inválidas");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen flex justify-center items-center bg-finansmart-sand">
      <form onSubmit={handleSubmit} className="bg-white p-8 rounded-card shadow-card w-full max-w-md space-y-4">
        <h1 className="font-poppins text-2xl text-finansmart-blue text-center">FinanSmart S.A.</h1>
        <p className="text-center text-sm text-gray-500">Smart credit. Smarter decisions.</p>
        {error && <div className="text-finansmart-riskred text-sm">{error}</div>}
        <div>
          <label className="text-sm font-semibold text-gray-600">Email</label>
          <input
            type="email"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            className="w-full border rounded-lg px-3 py-2 mt-1"
            required
          />
        </div>
        <div>
          <label className="text-sm font-semibold text-gray-600">Password</label>
          <input
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            className="w-full border rounded-lg px-3 py-2 mt-1"
            required
          />
        </div>
        <Button type="submit" disabled={loading} className="w-full">
          {loading ? "Ingresando..." : "Ingresar"}
        </Button>
        <p className="text-center text-sm text-gray-500">
          ¿Necesitas un crédito personal?{" "}
          <a href="/apply" className="text-finansmart-blue font-semibold">
            Solicítalo aquí
          </a>
        </p>
      </form>
    </div>
  );
};

export default Login;
