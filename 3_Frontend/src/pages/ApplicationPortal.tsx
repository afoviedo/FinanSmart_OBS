import { useMemo, useRef, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import api from "../services/apiClient";
import Card from "../components/Card";
import Button from "../components/Button";

type FormState = {
  full_name: string;
  email: string;
  phone: string;
  document_type: string;
  document_id: string;
  country_code: string;
  gender: string;
  marital_status: string;
  education_level: string;
  dependents: number;
  residence_duration: number;
  housing_status: string;
  employment_tenure: number;
  employment_type: string;
  occupation: string;
  annual_income: string;
  declared_expenses: string;
  amount_requested: string;
  term_months: number;
  notes: string;
};

const countryOptions = ["CRC", "ESV", "GUT", "HON", "NIC", "PAN"];
const genderOptions = ["Femenino", "Masculino", "Otro"];
const maritalOptions = ["Soltero", "Casado", "Divorciado", "Viudo"];
const educationOptions = ["Primaria", "Secundaria", "Universidad", "Posgrado"];
const housingOptions = ["Propia", "Alquilada", "Familiar"];
const employmentOptions = ["Permanente", "Temporal", "Independiente"];
const documentTypes = ["DNI", "Pasaporte", "Licencia", "Otro"];
const occupationOptions = [
  "Administrador",
  "Analista financiero",
  "Arquitecto",
  "Consultor",
  "Contable",
  "Desarrollador de software",
  "Diseñador gráfico",
  "Docente",
  "Enfermero",
  "Ingeniero civil",
  "Ingeniero industrial",
  "Médico",
  "Peluquero",
  "Policía",
  "Profesional de ventas",
  "Psicólogo",
  "Recepcionista",
  "Secretario administrativo",
  "Soldador",
  "Veterinario",
];

const initialState: FormState = {
  full_name: "",
  email: "",
  phone: "",
  document_type: "DNI",
  document_id: "",
  country_code: "ESV",
  gender: "Masculino",
  marital_status: "Soltero",
  education_level: "Universidad",
  dependents: 0,
  residence_duration: 1,
  housing_status: "Propia",
  employment_tenure: 1,
  employment_type: "Permanente",
  occupation: "",
  annual_income: "",
  declared_expenses: "",
  amount_requested: "",
  term_months: 24,
  notes: "",
};

const ApplicationPortal = () => {
  const [form, setForm] = useState<FormState>(initialState);
  const [submittedId, setSubmittedId] = useState<number | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [showValidation, setShowValidation] = useState(false);
  const formRef = useRef<HTMLFormElement | null>(null);

  const mutation = useMutation({
    mutationFn: async (payload: FormState) => {
      const body = {
        ...payload,
        dependents: Number(payload.dependents),
        residence_duration: Number(payload.residence_duration),
        employment_tenure: Number(payload.employment_tenure),
        annual_income: Number(payload.annual_income || 0).toFixed(2),
        declared_expenses: Number(payload.declared_expenses || 0).toFixed(2),
        amount_requested: Number(payload.amount_requested || 0).toFixed(2),
      };
      const { data } = await api.post("/public/applications", body);
      return data;
    },
    onSuccess: (data) => {
      setSubmittedId(data.id);
      setErrorMessage(null);
      setForm(initialState);
    },
    onError: () => {
      setErrorMessage("No pudimos registrar tu solicitud. Intenta nuevamente o contáctanos.");
    },
  });

  const isValid = useMemo(() => {
    const requiredFields = [
      form.full_name,
      form.email,
      form.phone,
      form.document_id,
      form.occupation,
      form.annual_income,
      form.amount_requested,
    ];
    return requiredFields.every(Boolean);
  }, [form]);

  const handleChange = (field: keyof FormState, value: string | number) => {
    setForm((prev) => ({ ...prev, [field]: value }));
  };

  const handleSubmit = (event: React.FormEvent) => {
    event.preventDefault();
    setShowValidation(true);
    if (formRef.current && !formRef.current.reportValidity()) {
      setErrorMessage("Por favor completa los campos marcados como obligatorios.");
      return;
    }
    if (!isValid || mutation.isLoading) {
      setErrorMessage("Por favor completa los campos marcados como obligatorios.");
      return;
    }
    setErrorMessage(null);
    setShowValidation(false);
    mutation.mutate(form);
  };

  return (
    <div className="min-h-screen bg-finansmart-sand dark:bg-[#050915] transition-colors flex flex-col items-center py-10 px-4">
      <div className="max-w-4xl w-full space-y-6">
        <div className="text-center space-y-2">
          <p className="uppercase tracking-widest text-sm text-finansmart-green dark:text-[#A3D97A]">FinanSmart S.A.</p>
          <h1 className="font-poppins text-3xl text-finansmart-blue dark:text-white">Solicita tu crédito en minutos</h1>
          <p className="text-gray-600 dark:text-gray-300">
            Completa el formulario con tus datos personales y financieros. Nuestro equipo de análisis se pondrá en
            contacto contigo en menos de 24 horas hábiles.
          </p>
        </div>

        {submittedId && (
          <div className="bg-white p-4 rounded-card shadow-card text-finansmart-green font-semibold">
            ¡Gracias por tu interés! Hemos recibido tu solicitud #{submittedId}. Un asesor se comunicará contigo muy
            pronto.
          </div>
        )}

        <Card title="Datos personales">
          <form ref={formRef} className="space-y-6 mt-4" onSubmit={handleSubmit} noValidate>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <InputField required label="Nombre completo" value={form.full_name} onChange={(v) => handleChange("full_name", v)} />
              <InputField required label="Correo electrónico" type="email" value={form.email} onChange={(v) => handleChange("email", v)} />
              <InputField required label="Teléfono" value={form.phone} onChange={(v) => handleChange("phone", v)} />
              <SelectField required label="Tipo de documento" value={form.document_type} options={documentTypes} onChange={(v) => handleChange("document_type", v)} />
              <InputField required label="Número de documento" value={form.document_id} onChange={(v) => handleChange("document_id", v)} />
              <SelectField required label="País de residencia" value={form.country_code} options={countryOptions} onChange={(v) => handleChange("country_code", v)} />
              <SelectField required label="Género" value={form.gender} options={genderOptions} onChange={(v) => handleChange("gender", v)} />
              <SelectField required label="Estado civil" value={form.marital_status} options={maritalOptions} onChange={(v) => handleChange("marital_status", v)} />
              <SelectField required label="Nivel educativo" value={form.education_level} options={educationOptions} onChange={(v) => handleChange("education_level", v)} />
              <SelectField required label="Situación vivienda" value={form.housing_status} options={housingOptions} onChange={(v) => handleChange("housing_status", v)} />
              <NumberField required label="Dependientes" min={0} max={10} value={form.dependents} onChange={(v) => handleChange("dependents", v)} />
              <NumberField required label="Años en residencia actual" min={0} max={60} value={form.residence_duration} onChange={(v) => handleChange("residence_duration", v)} />
            </div>

            <Card title="Situación laboral y financiera">
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mt-4">
                <SelectField required label="Tipo de empleo" value={form.employment_type} options={employmentOptions} onChange={(v) => handleChange("employment_type", v)} />
                <NumberField required label="Años de experiencia laboral" min={0} max={60} value={form.employment_tenure} onChange={(v) => handleChange("employment_tenure", v)} />
                <AutocompleteField
                  required
                  label="Ocupación"
                  value={form.occupation}
                  options={occupationOptions}
                  onChange={(v) => handleChange("occupation", v)}
                />
                <InputField required label="Ingreso anual (USD)" type="number" value={form.annual_income} onChange={(v) => handleChange("annual_income", v)} />
                <InputField label="Gastos mensuales declarados (USD)" type="number" value={form.declared_expenses} onChange={(v) => handleChange("declared_expenses", v)} />
              </div>
            </Card>

            <Card title="Detalle del crédito">
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mt-4">
                <InputField required label="Monto solicitado (USD)" type="number" value={form.amount_requested} onChange={(v) => handleChange("amount_requested", v)} />
                <NumberField required label="Plazo (meses)" min={6} max={84} value={form.term_months} onChange={(v) => handleChange("term_months", v)} />
                <textarea
                  className="w-full border rounded-lg px-3 py-2 mt-1"
                  rows={3}
                  placeholder="Comentarios adicionales (opcional)"
                  value={form.notes}
                  onChange={(event) => handleChange("notes", event.target.value)}
                />
              </div>
            </Card>

            {errorMessage && <div className="text-finansmart-riskred text-sm">{errorMessage}</div>}
            {showValidation && !isValid && (
              <div className="text-sm text-finansmart-riskred">Completa los campos obligatorios marcados con *.</div>
            )}
            <div className="flex justify-end">
              <Button type="submit" disabled={!isValid || mutation.isLoading}>
                {mutation.isLoading ? "Enviando..." : "Enviar solicitud"}
              </Button>
            </div>
          </form>
        </Card>
      </div>
    </div>
  );
};

type InputProps = {
  label: string;
  value: string;
  onChange: (value: string) => void;
  type?: string;
  required?: boolean;
};

const InputField = ({ label, value, onChange, type = "text", required = false }: InputProps) => (
  <label className="text-sm font-semibold text-gray-600 flex flex-col">
    <span>
      {label}
      {required && <span className="text-finansmart-riskred"> *</span>}
    </span>
    <input
      type={type}
      value={value}
      onChange={(event) => onChange(event.target.value)}
      className="w-full border rounded-lg px-3 py-2 mt-1"
      required={required}
    />
  </label>
);

type SelectProps = {
  label: string;
  value: string;
  options: string[];
  onChange: (value: string) => void;
  required?: boolean;
};

const SelectField = ({ label, value, options, onChange, required = false }: SelectProps) => (
  <label className="text-sm font-semibold text-gray-600 flex flex-col">
    <span>
      {label}
      {required && <span className="text-finansmart-riskred"> *</span>}
    </span>
    <select
      className="w-full border rounded-lg px-3 py-2 mt-1"
      value={value}
      onChange={(event) => onChange(event.target.value)}
      required={required}
    >
      {options.map((option) => (
        <option key={option} value={option}>
          {option}
        </option>
      ))}
    </select>
  </label>
);

type NumberFieldProps = {
  label: string;
  min: number;
  max: number;
  value: number;
  onChange: (value: number) => void;
  required?: boolean;
};

const NumberField = ({ label, min, max, value, onChange, required = false }: NumberFieldProps) => (
  <label className="text-sm font-semibold text-gray-600 flex flex-col">
    <span>
      {label}
      {required && <span className="text-finansmart-riskred"> *</span>}
    </span>
    <input
      type="number"
      min={min}
      max={max}
      value={value}
      onChange={(event) => onChange(Number(event.target.value))}
      className="w-full border rounded-lg px-3 py-2 mt-1"
      required={required}
    />
  </label>
);

type AutocompleteFieldProps = {
  label: string;
  value: string;
  options: string[];
  onChange: (value: string) => void;
  required?: boolean;
};

const AutocompleteField = ({ label, value, options, onChange, required = false }: AutocompleteFieldProps) => (
  <label className="text-sm font-semibold text-gray-600 flex flex-col">
    <span>
      {label}
      {required && <span className="text-finansmart-riskred"> *</span>}
    </span>
    <input
      list="occupations"
      value={value}
      onChange={(event) => onChange(event.target.value)}
      className="w-full border rounded-lg px-3 py-2 mt-1"
      placeholder="Ej: Ingeniero civil"
      required={required}
    />
    <datalist id="occupations">
      {options.map((option) => (
        <option key={option} value={option} />
      ))}
    </datalist>
  </label>
);

export default ApplicationPortal;

