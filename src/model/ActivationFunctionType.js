export class ActivationFunctionType {
  static SIGMOID = "sigmoid";
  static TANH = "tanh";
  static RELU = "relu";
  static LINEAR = "linear";

  static ALL = [
    ActivationFunctionType.SIGMOID,
    ActivationFunctionType.TANH,
    ActivationFunctionType.RELU,
    ActivationFunctionType.LINEAR,
  ];

  static isValid(value) {
    return ActivationFunctionType.ALL.includes(value);
  }

  static fromValue(value, fallback = ActivationFunctionType.SIGMOID) {
    return ActivationFunctionType.isValid(value) ? value : fallback;
  }
}
