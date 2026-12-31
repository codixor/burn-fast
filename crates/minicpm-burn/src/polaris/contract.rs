// Required, out-of-domain operations for the pinned burn-backend 0.22.1 API.
// This private inference device deliberately has no fallback device.
use super::{Card, GgmlType, GpuTensor, Native, Tensor};
use burn_backend::{ops::*, quantization::QuantizationParametersPrimitive, *};
use burn_std::{IndexingUpdateOp, QuantScheme};

macro_rules! outside {
    ($(fn $name:ident ($($args:tt)*) -> $out:ty;)*) => {
        $(#[allow(unused_variables)]
        fn $name($($args)*) -> $out { panic!(concat!("not a MiniCPM inference operation: ",stringify!($name))) })*
    }
}
impl FloatTensorOps<Self> for Native {
    native_ops!();
    async fn float_into_data(_t: Tensor) -> Result<TensorData, ExecutionError> {
        Err(super::unavailable())
    }
    outside! {
        fn float_from_data(data: TensorData, device: &Card) -> Tensor;
        fn float_random(shape: Shape, distribution: Distribution, device: &Card, dtype: FloatDType) -> Tensor;
        fn float_to_device(tensor: Tensor, device: &Card) -> Tensor;
        fn float_into_int(tensor: Tensor, out_dtype: IntDType) -> Tensor;
        fn float_empty(shape: Shape, device: &Card, dtype: FloatDType) -> Tensor;
        fn float_add_scalar(lhs: Tensor, rhs: Scalar) -> Tensor;
        fn float_sub(lhs: Tensor, rhs: Tensor) -> Tensor;
        fn float_sub_scalar(lhs: Tensor, rhs: Scalar) -> Tensor;
        fn float_mul(lhs: Tensor, rhs: Tensor) -> Tensor;
        fn float_mul_scalar(lhs: Tensor, rhs: Scalar) -> Tensor;
        fn float_div(lhs: Tensor, rhs: Tensor) -> Tensor;
        fn float_div_scalar(lhs: Tensor, rhs: Scalar) -> Tensor;
        fn float_remainder(lhs: Tensor, rhs: Tensor) -> Tensor;
        fn float_remainder_scalar(lhs: Tensor, rhs: Scalar) -> Tensor;
        fn float_cross(lhs: Tensor, rhs: Tensor, dim: usize) -> Tensor;
        fn float_recip(tensor: Tensor) -> Tensor;
        fn float_swap_dims(tensor: Tensor, dim1: usize, dim2: usize) -> Tensor;
        fn float_permute(tensor: Tensor, axes: &[usize]) -> Tensor;
        fn float_flip(tensor: Tensor, axes: &[usize]) -> Tensor;
        fn float_gather(dim: usize, tensor: Tensor, indices: Tensor) -> Tensor;
        fn float_scatter(dim: usize, tensor: Tensor, indices: Tensor, value: Tensor, update: IndexingUpdateOp) -> Tensor;
        fn float_select(tensor: Tensor, dim: usize, indices: Tensor) -> Tensor;
        fn float_select_assign(tensor: Tensor, dim: usize, indices: Tensor, value: Tensor, update: IndexingUpdateOp) -> Tensor;
        fn float_slice(tensor: Tensor, slices: &[Slice]) -> Tensor;
        fn float_slice_assign(tensor: Tensor, slices: &[Slice], value: Tensor) -> Tensor;
        fn float_mask_where(tensor: Tensor, mask: Tensor, value: Tensor) -> Tensor;
        fn float_mask_fill(tensor: Tensor, mask: Tensor, value: Scalar) -> Tensor;
        fn float_equal(lhs: Tensor, rhs: Tensor, out_dtype: BoolDType) -> Tensor;
        fn float_equal_elem(lhs: Tensor, rhs: Scalar, out_dtype: BoolDType) -> Tensor;
        fn float_greater(lhs: Tensor, rhs: Tensor, out_dtype: BoolDType) -> Tensor;
        fn float_greater_elem(lhs: Tensor, rhs: Scalar, out_dtype: BoolDType) -> Tensor;
        fn float_greater_equal(lhs: Tensor, rhs: Tensor, out_dtype: BoolDType) -> Tensor;
        fn float_greater_equal_elem(lhs: Tensor, rhs: Scalar, out_dtype: BoolDType) -> Tensor;
        fn float_lower(lhs: Tensor, rhs: Tensor, out_dtype: BoolDType) -> Tensor;
        fn float_lower_elem(lhs: Tensor, rhs: Scalar, out_dtype: BoolDType) -> Tensor;
        fn float_lower_equal(lhs: Tensor, rhs: Tensor, out_dtype: BoolDType) -> Tensor;
        fn float_lower_equal_elem(lhs: Tensor, rhs: Scalar, out_dtype: BoolDType) -> Tensor;
        fn float_sum(tensor: Tensor) -> Tensor;
        fn float_sum_dim(tensor: Tensor, dim: usize) -> Tensor;
        fn float_mean_dim(tensor: Tensor, dim: usize) -> Tensor;
        fn float_cumsum(tensor: Tensor, dim: usize) -> Tensor;
        fn float_cumprod(tensor: Tensor, dim: usize) -> Tensor;
        fn float_cummin(tensor: Tensor, dim: usize) -> Tensor;
        fn float_cummax(tensor: Tensor, dim: usize) -> Tensor;
        fn float_cast(tensor: Tensor, dtype: FloatDType) -> Tensor;
        fn float_exp(tensor: Tensor) -> Tensor;
        fn float_log(tensor: Tensor) -> Tensor;
        fn float_log1p(tensor: Tensor) -> Tensor;
        fn float_powf(lhs: Tensor, rhs: Tensor) -> Tensor;
        fn float_powf_scalar_impl(tensor: Tensor, value: Scalar) -> Tensor;
        fn float_sqrt(tensor: Tensor) -> Tensor;
        fn float_abs(tensor: Tensor) -> Tensor;
        fn float_cos(tensor: Tensor) -> Tensor;
        fn float_sin(tensor: Tensor) -> Tensor;
        fn float_tan(tensor: Tensor) -> Tensor;
        fn float_cosh(tensor: Tensor) -> Tensor;
        fn float_sinh(tensor: Tensor) -> Tensor;
        fn float_tanh(tensor: Tensor) -> Tensor;
        fn float_acos(tensor: Tensor) -> Tensor;
        fn float_acosh(tensor: Tensor) -> Tensor;
        fn float_asin(tensor: Tensor) -> Tensor;
        fn float_asinh(tensor: Tensor) -> Tensor;
        fn float_atan(tensor: Tensor) -> Tensor;
        fn float_atanh(tensor: Tensor) -> Tensor;
        fn float_atan2(lhs: Tensor, rhs: Tensor) -> Tensor;
        fn float_round(tensor: Tensor) -> Tensor;
        fn float_floor(tensor: Tensor) -> Tensor;
        fn float_ceil(tensor: Tensor) -> Tensor;
        fn float_trunc(tensor: Tensor) -> Tensor;
        fn float_erf(tensor: Tensor) -> Tensor;
        fn float_argmin(tensor: Tensor, dim: usize, out_dtype: IntDType) -> Tensor;
        fn float_expand(tensor: Tensor, shape: Shape) -> Tensor;
        fn float_unfold(tensor: Tensor, dim: usize, size: usize, step: usize) -> Tensor;
    }
}
impl IntTensorOps<Self> for Native {
    async fn int_into_data(_t: Tensor) -> Result<TensorData, ExecutionError> {
        Err(super::unavailable())
    }
    outside! {
        fn int_empty(shape: Shape, device: &Card, dtype: IntDType) -> Tensor;
        fn int_from_data(data: TensorData, device: &Card) -> Tensor;
        fn int_to_device(tensor: Tensor, device: &Card) -> Tensor;
        fn int_reshape(tensor: Tensor, shape: Shape) -> Tensor;
        fn int_slice(tensor: Tensor, slices: &[Slice]) -> Tensor;
        fn int_slice_assign(tensor: Tensor, slices: &[Slice], value: Tensor) -> Tensor;
        fn int_into_float(tensor: Tensor, out_dtype: FloatDType) -> Tensor;
        fn int_mask_where(tensor: Tensor, mask: Tensor, value: Tensor) -> Tensor;
        fn int_mask_fill(tensor: Tensor, mask: Tensor, value: Scalar) -> Tensor;
        fn int_gather(dim: usize, tensor: Tensor, indices: Tensor) -> Tensor;
        fn int_scatter(dim: usize, tensor: Tensor, indices: Tensor, value: Tensor, update: IndexingUpdateOp) -> Tensor;
        fn int_select(tensor: Tensor, dim: usize, indices: Tensor) -> Tensor;
        fn int_select_assign(tensor: Tensor, dim: usize, indices: Tensor, value: Tensor, update: IndexingUpdateOp) -> Tensor;
        fn int_equal(lhs: Tensor, rhs: Tensor, out_dtype: BoolDType) -> Tensor;
        fn int_equal_elem(lhs: Tensor, rhs: Scalar, out_dtype: BoolDType) -> Tensor;
        fn int_greater(lhs: Tensor, rhs: Tensor, out_dtype: BoolDType) -> Tensor;
        fn int_greater_elem(lhs: Tensor, rhs: Scalar, out_dtype: BoolDType) -> Tensor;
        fn int_greater_equal(lhs: Tensor, rhs: Tensor, out_dtype: BoolDType) -> Tensor;
        fn int_greater_equal_elem(lhs: Tensor, rhs: Scalar, out_dtype: BoolDType) -> Tensor;
        fn int_lower(lhs: Tensor, rhs: Tensor, out_dtype: BoolDType) -> Tensor;
        fn int_lower_elem(lhs: Tensor, rhs: Scalar, out_dtype: BoolDType) -> Tensor;
        fn int_lower_equal(lhs: Tensor, rhs: Tensor, out_dtype: BoolDType) -> Tensor;
        fn int_lower_equal_elem(lhs: Tensor, rhs: Scalar, out_dtype: BoolDType) -> Tensor;
        fn int_add(lhs: Tensor, rhs: Tensor) -> Tensor;
        fn int_add_scalar(lhs: Tensor, rhs: Scalar) -> Tensor;
        fn int_sub(lhs: Tensor, rhs: Tensor) -> Tensor;
        fn int_sub_scalar(lhs: Tensor, rhs: Scalar) -> Tensor;
        fn int_mul(lhs: Tensor, rhs: Tensor) -> Tensor;
        fn int_mul_scalar(lhs: Tensor, rhs: Scalar) -> Tensor;
        fn int_div(lhs: Tensor, rhs: Tensor) -> Tensor;
        fn int_div_scalar(lhs: Tensor, rhs: Scalar) -> Tensor;
        fn int_remainder(lhs: Tensor, rhs: Tensor) -> Tensor;
        fn int_remainder_scalar(lhs: Tensor, rhs: Scalar) -> Tensor;
        fn int_matmul(lhs: Tensor, rhs: Tensor) -> Tensor;
        fn int_sum(tensor: Tensor) -> Tensor;
        fn int_sum_dim(tensor: Tensor, dim: usize) -> Tensor;
        fn int_prod(tensor: Tensor) -> Tensor;
        fn int_prod_dim(tensor: Tensor, dim: usize) -> Tensor;
        fn int_mean_dim(tensor: Tensor, dim: usize) -> Tensor;
        fn int_cumsum(tensor: Tensor, dim: usize) -> Tensor;
        fn int_cumprod(tensor: Tensor, dim: usize) -> Tensor;
        fn int_cummin(tensor: Tensor, dim: usize) -> Tensor;
        fn int_cummax(tensor: Tensor, dim: usize) -> Tensor;
        fn int_argmax(tensor: Tensor, dim: usize) -> Tensor;
        fn int_argmin(tensor: Tensor, dim: usize) -> Tensor;
        fn int_abs(tensor: Tensor) -> Tensor;
        fn int_swap_dims(tensor: Tensor, dim1: usize, dim2: usize) -> Tensor;
        fn int_permute(tensor: Tensor, axes: &[usize]) -> Tensor;
        fn int_flip(tensor: Tensor, axes: &[usize]) -> Tensor;
        fn int_random(shape: Shape, distribution: Distribution, device: &Card, dtype: IntDType) -> Tensor;
        fn int_expand(tensor: Tensor, shape: Shape) -> Tensor;
        fn bitwise_and(lhs: Tensor, rhs: Tensor) -> Tensor;
        fn bitwise_and_scalar(lhs: Tensor, rhs: Scalar) -> Tensor;
        fn bitwise_or(lhs: Tensor, rhs: Tensor) -> Tensor;
        fn bitwise_or_scalar(lhs: Tensor, rhs: Scalar) -> Tensor;
        fn bitwise_xor(lhs: Tensor, rhs: Tensor) -> Tensor;
        fn bitwise_xor_scalar(lhs: Tensor, rhs: Scalar) -> Tensor;
        fn bitwise_not(tensor: Tensor) -> Tensor;
        fn bitwise_left_shift(lhs: Tensor, rhs: Tensor) -> Tensor;
        fn bitwise_left_shift_scalar(lhs: Tensor, rhs: Scalar) -> Tensor;
        fn bitwise_right_shift(lhs: Tensor, rhs: Tensor) -> Tensor;
        fn bitwise_right_shift_scalar(lhs: Tensor, rhs: Scalar) -> Tensor;
        fn int_cast(tensor: Tensor, dtype: IntDType) -> Tensor;
        fn int_unfold(tensor: Tensor, dim: usize, size: usize, step: usize) -> Tensor;
    }
}
impl BoolTensorOps<Self> for Native {
    async fn bool_into_data(_t: Tensor) -> Result<TensorData, ExecutionError> {
        Err(super::unavailable())
    }
    outside! {
        fn bool_empty(shape: Shape, device: &Card, dtype: BoolDType) -> Tensor;
        fn bool_zeros(shape: Shape, device: &Card, dtype: BoolDType) -> Tensor;
        fn bool_ones(shape: Shape, device: &Card, dtype: BoolDType) -> Tensor;
        fn bool_from_data(data: TensorData, device: &Card) -> Tensor;
        fn bool_into_int(tensor: Tensor, out_dtype: IntDType) -> Tensor;
        fn bool_into_float(tensor: Tensor, out_dtype: FloatDType) -> Tensor;
        fn bool_to_device(tensor: Tensor, device: &Card) -> Tensor;
        fn bool_reshape(tensor: Tensor, shape: Shape) -> Tensor;
        fn bool_slice(tensor: Tensor, slices: &[Slice]) -> Tensor;
        fn bool_slice_assign(tensor: Tensor, slices: &[Slice], value: Tensor) -> Tensor;
        fn bool_mask_where(tensor: Tensor, mask: Tensor, value: Tensor) -> Tensor;
        fn bool_mask_fill(tensor: Tensor, mask: Tensor, value: Scalar) -> Tensor;
        fn bool_gather(dim: usize, tensor: Tensor, indices: Tensor) -> Tensor;
        fn bool_scatter_or(dim: usize, tensor: Tensor, indices: Tensor, value: Tensor) -> Tensor;
        fn bool_select(tensor: Tensor, dim: usize, indices: Tensor) -> Tensor;
        fn bool_select_or(tensor: Tensor, dim: usize, indices: Tensor, value: Tensor) -> Tensor;
        fn bool_equal(lhs: Tensor, rhs: Tensor) -> Tensor;
        fn bool_equal_elem(lhs: Tensor, rhs: Scalar) -> Tensor;
        fn bool_not(tensor: Tensor) -> Tensor;
        fn bool_and(lhs: Tensor, rhs: Tensor) -> Tensor;
        fn bool_or(lhs: Tensor, rhs: Tensor) -> Tensor;
        fn bool_swap_dims(tensor: Tensor, dim1: usize, dim2: usize) -> Tensor;
        fn bool_permute(tensor: Tensor, axes: &[usize]) -> Tensor;
        fn bool_flip(tensor: Tensor, axes: &[usize]) -> Tensor;
        fn bool_expand(tensor: Tensor, shape: Shape) -> Tensor;
        fn bool_unfold(tensor: Tensor, dim: usize, size: usize, step: usize) -> Tensor;
    }
}
impl QTensorOps<Self> for Native {
    async fn q_into_data(_t: Tensor) -> Result<TensorData, ExecutionError> {
        Err(super::unavailable())
    }
    outside! {
        fn q_from_data(data: TensorData, device: &Card) -> Tensor;
        fn quantize(tensor: Tensor, scheme: &QuantScheme, qparams: QuantizationParametersPrimitive<Self>) -> Tensor;
        fn dequantize(tensor: Tensor, dtype: FloatDType) -> Tensor;
        fn q_to_device(tensor: Tensor, device: &Card) -> Tensor;
        fn q_reshape(tensor: Tensor, shape: Shape) -> Tensor;
        fn q_swap_dims(tensor: Tensor, dim1: usize, dim2: usize) -> Tensor;
        fn q_permute(tensor: Tensor, axes: &[usize]) -> Tensor;
        fn q_flip(tensor: Tensor, axes: &[usize]) -> Tensor;
    }
}
impl ModuleOps<Self> for Native {
    outside! {
        fn conv2d(x: Tensor, weight: Tensor, bias: Option<Tensor>, options: ConvOptions<2>) -> Tensor;
        fn deform_conv2d(x: Tensor, offset: Tensor, weight: Tensor, mask: Option<Tensor>, bias: Option<Tensor>, options: DeformConvOptions<2>) -> Tensor;
        fn deform_conv2d_backward(x: Tensor, offset: Tensor, weight: Tensor, mask: Option<Tensor>, bias: Option<Tensor>, output_grad: Tensor, options: DeformConvOptions<2>) -> DeformConv2dBackward<Self>;
        fn conv3d(x: Tensor, weight: Tensor, bias: Option<Tensor>, options: ConvOptions<3>) -> Tensor;
        fn conv_transpose2d(x: Tensor, weight: Tensor, bias: Option<Tensor>, options: ConvTransposeOptions<2>) -> Tensor;
        fn conv_transpose3d(x: Tensor, weight: Tensor, bias: Option<Tensor>, options: ConvTransposeOptions<3>) -> Tensor;
        fn avg_pool2d(x: Tensor, kernel_size: [usize; 2], stride: [usize; 2], padding: [usize; 2], count_include_pad: bool, ceil_mode: bool) -> Tensor;
        fn avg_pool2d_backward(x: Tensor, grad: Tensor, kernel_size: [usize; 2], stride: [usize; 2], padding: [usize; 2], count_include_pad: bool, ceil_mode: bool) -> Tensor;
        fn adaptive_avg_pool2d(x: Tensor, output_size: [usize; 2]) -> Tensor;
        fn adaptive_avg_pool2d_backward(x: Tensor, grad: Tensor) -> Tensor;
        fn adaptive_avg_pool3d(x: Tensor, output_size: [usize; 3]) -> Tensor;
        fn adaptive_avg_pool3d_backward(x: Tensor, grad: Tensor) -> Tensor;
        fn max_pool2d(x: Tensor, kernel_size: [usize; 2], stride: [usize; 2], padding: [usize; 2], dilation: [usize; 2], ceil_mode: bool) -> Tensor;
        fn max_pool2d_with_indices(x: Tensor, kernel_size: [usize; 2], stride: [usize; 2], padding: [usize; 2], dilation: [usize; 2], ceil_mode: bool, indices_dtype: IntDType) -> MaxPool2dWithIndices<Self>;
        fn max_pool2d_with_indices_backward(x: Tensor, kernel_size: [usize; 2], stride: [usize; 2], padding: [usize; 2], dilation: [usize; 2], ceil_mode: bool, output_grad: Tensor, indices: Tensor) -> MaxPool2dBackward<Self>;
        fn interpolate(x: Tensor, output_size: [usize; 2], options: InterpolateOptions) -> Tensor;
        fn interpolate_backward(x: Tensor, grad: Tensor, output_size: [usize; 2], options: InterpolateOptions) -> Tensor;
        fn attention(query: Tensor, key: Tensor, value: Tensor, mask: Option<Tensor>, attn_bias: Option<Tensor>, options: AttentionModuleOptions) -> Tensor;
    }
}
impl ActivationOps<Self> for Native {}
impl TransactionOps<Self> for Native {}
impl distributed::DistributedOps<Self> for Native {}
