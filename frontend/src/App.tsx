import { BrowserRouter, Routes, Route } from "react-router-dom";
import { AdminDashboard } from "./pages/AdminDashboard";
import { StudentPanel } from "./pages/StudentPanel";

function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<AdminDashboard />} />
        <Route path="/student" element={<StudentPanel />} />
      </Routes>
    </BrowserRouter>
  );
}

export default App;
