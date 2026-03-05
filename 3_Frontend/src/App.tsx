import { Navigate, Route, Routes } from "react-router-dom";

import Layout from "./components/Layout";
import { useAuth } from "./hooks/useAuth";
import ApplicationDetail from "./pages/ApplicationDetail";
import ApplicationPortal from "./pages/ApplicationPortal";
import Applications from "./pages/Applications";
import Dashboard from "./pages/Dashboard";
import Login from "./pages/Login";
import Rules from "./pages/Rules";

const App = () => {
  const { isAuthenticated } = useAuth();

  if (!isAuthenticated) {
    return (
      <Routes>
        <Route path="/apply" element={<ApplicationPortal />} />
        <Route path="/login" element={<Login />} />
        <Route path="*" element={<Navigate to="/apply" />} />
      </Routes>
    );
  }

  return (
    <Routes>
      <Route path="/apply" element={<ApplicationPortal />} />
      <Route element={<Layout />}>
        <Route path="/" element={<Navigate to="/dashboard" />} />
        <Route path="/dashboard" element={<Dashboard />} />
        <Route path="/applications" element={<Applications />} />
        <Route path="/applications/:id" element={<ApplicationDetail />} />
        <Route path="/rules" element={<Rules />} />
        <Route path="*" element={<Navigate to="/dashboard" />} />
      </Route>
    </Routes>
  );
};

export default App;
