// Seam360GS modifications and attribution update, 2026-12-21.
// Portions of this file correspond to the OmniGS panoramic rasterizer.
// Copyright (C) 2024 Longwei Li and Hui Cheng, Sun Yat-sen University.
// Copyright (C) 2024 Huajian Huang and Sai-Kit Yeung, Hong Kong University of Science and Technology.
// See ../NOTICE_OMNIGS.md for the upstream notice and license texts.

 /*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#ifndef CUDA_RASTERIZER_AUXILIARY_H_INCLUDED
#define CUDA_RASTERIZER_AUXILIARY_H_INCLUDED

#include "config.h"
#include "stdio.h"

#define BLOCK_SIZE (BLOCK_X * BLOCK_Y)
#define NUM_WARPS (BLOCK_SIZE/32)

__device__ const float M_1_PIf32_ = 0.31830988618379067154f;
__device__ const float M_2_PIf32_ = 0.63661977236758134308f;
// Spherical harmonics coefficients
__device__ const float SH_C0 = 0.28209479177387814f;
__device__ const float SH_C1 = 0.4886025119029199f;
__device__ const float SH_C2[] = {
	1.0925484305920792f,
	-1.0925484305920792f,
	0.31539156525252005f,
	-1.0925484305920792f,
	0.5462742152960396f
};
__device__ const float SH_C3[] = {
	-0.5900435899266435f,
	2.890611442640554f,
	-0.4570457994644658f,
	0.3731763325901154f,
	-0.4570457994644658f,
	1.445305721320277f,
	-0.5900435899266435f
};

__forceinline__ __device__ float ndc2Pix(float v, int S)
{
	return ((v + 1.0) * S - 1.0) * 0.5;
}

__forceinline__ __device__ void getRect(const float2 p, int max_radius, uint2& rect_min, uint2& rect_max, dim3 grid)
{
    unsigned int max_radius_x = max_radius;
    unsigned int max_radius_y = max_radius;
rect_min = {
    min((unsigned int)grid.x, max((unsigned int)0, (unsigned int)((p.x - max_radius_x) / BLOCK_X))),
    min((unsigned int)(grid.y), max((unsigned int)0, (unsigned int)((p.y - max_radius_y) / BLOCK_Y)))
};
rect_max = {
    min((unsigned int)grid.x, max((unsigned int)0, (unsigned int)((p.x + max_radius_x + BLOCK_X - 1) / BLOCK_X))),
    min((unsigned int)(grid.y), max((unsigned int)0, (unsigned int)((p.y + max_radius_y + BLOCK_Y - 1) / BLOCK_Y)))
};
}

__forceinline__ __device__ float3 transformPoint4x3(const float3& p, const float* matrix)
{
	float3 transformed = {
		matrix[0] * p.x + matrix[4] * p.y + matrix[8] * p.z + matrix[12],
		matrix[1] * p.x + matrix[5] * p.y + matrix[9] * p.z + matrix[13],
		matrix[2] * p.x + matrix[6] * p.y + matrix[10] * p.z + matrix[14],
	};
	return transformed;
}

__forceinline__ __device__ float3 transformVec4x3Transpose(const float3& p, const float* matrix)
{
	float3 transformed = {
		matrix[0] * p.x + matrix[1] * p.y + matrix[2] * p.z,
		matrix[4] * p.x + matrix[5] * p.y + matrix[6] * p.z,
		matrix[8] * p.x + matrix[9] * p.y + matrix[10] * p.z,
	};
	return transformed;
}

__forceinline__ __device__ float3 dnormvdv(float3 v, float3 dv)
{
	float sum2 = v.x * v.x + v.y * v.y + v.z * v.z;
	float invsum32 = 1.0f / sqrt(sum2 * sum2 * sum2);

	float3 dnormvdv;
	dnormvdv.x = ((+sum2 - v.x * v.x) * dv.x - v.y * v.x * dv.y - v.z * v.x * dv.z) * invsum32;
	dnormvdv.y = (-v.x * v.y * dv.x + (sum2 - v.y * v.y) * dv.y - v.z * v.y * dv.z) * invsum32;
	dnormvdv.z = (-v.x * v.z * dv.x - v.y * v.z * dv.y + (sum2 - v.z * v.z) * dv.z) * invsum32;
	return dnormvdv;
}

__forceinline__ __device__ bool too_close(
	const float3& p_orig,
	const float* viewmatrix, /*Tcw*/
	float4& pr_view)
{
	// Bring points to camera
	float3 p_view = transformPoint4x3(p_orig, viewmatrix);

	float rr = p_view.x * p_view.x + p_view.y * p_view.y + p_view.z * p_view.z;

	if (rr <= 0.0025f)// || ((p_proj.x < -1.3 || p_proj.x > 1.3 || p_proj.y < -1.3 || p_proj.y > 1.3)))
	{
		return true;
	}

	float r = sqrtf(rr);
	pr_view.x = p_view.x;
	pr_view.y = p_view.y;
	pr_view.z = p_view.z;
	pr_view.w = r;

	return false;
}

__forceinline__ __device__ float2 point3ToLonlatScreen(const float4& pt_and_r)
{
	float inv_r = 1.0f / (pt_and_r.w + 0.0000001f);

	float lon = atan2f(pt_and_r.x, pt_and_r.z);
	float lat = asinf(pt_and_r.y * inv_r);

	float2 scr = {
		lon * M_1_PIf32_,
		lat * M_2_PIf32_
	};
	return scr;
}

#define CHECK_CUDA(A, debug) \
A; if(debug) { \
auto ret = cudaDeviceSynchronize(); \
if (ret != cudaSuccess) { \
std::cerr << "\n[CUDA ERROR] in " << __FILE__ << "\nLine " << __LINE__ << ": " << cudaGetErrorString(ret); \
throw std::runtime_error(cudaGetErrorString(ret)); \
} \
}



#endif