import { normalizeBase } from "./apiClient";

describe("normalizeBase", () => {
  it("devuelve cadena vacía para undefined o vacío", () => {
    expect(normalizeBase(undefined)).toBe("");
    expect(normalizeBase("")).toBe("");
  });

  it("quita la barra final", () => {
    expect(normalizeBase("http://localhost:8000/")).toBe("http://localhost:8000");
  });

  it("quita espacios alrededor de la URL", () => {
    expect(normalizeBase("  https://x.pe  ")).toBe("https://x.pe");
  });
});
