# OmniGS rasterizer attribution

Seam360GS uses portions of the [OmniGS panoramic rasterizer](https://github.com/liquorleaf/OmniGS/tree/9f3715ae57c9dd2d395034121f1b3528e9e272f1/cuda_rasterizer). The linked revision is the attribution reference. The local implementation has been modified for Seam360GS. Attribution updated on 2026-12-21.

Files with corresponding projection, derivative or integration code

- [auxiliary.h](cuda_rasterizer/auxiliary.h)
- [backward.cu](cuda_rasterizer/backward.cu)
- [backward.h](cuda_rasterizer/backward.h)
- [forward.cu](cuda_rasterizer/forward.cu)
- [rasterizer_impl.cu](cuda_rasterizer/rasterizer_impl.cu)

## Upstream notice

The following notice is reproduced from OmniGS. Its references to the files and software describe the upstream project.

```text
/**
 * This file is part of OmniGS
 *
 * Copyright (C) 2024 Longwei Li and Hui Cheng, Sun Yat-sen University.
 * Copyright (C) 2024 Huajian Huang and Sai-Kit Yeung, Hong Kong University of Science and Technology.
 *
 * OmniGS is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
 * License as published by the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * OmniGS is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even
 * the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License along with OmniGS.
 * If not, see <http://www.gnu.org/licenses/>.
 *
 * OmniGS is Derivative Works of Gaussian Splatting.
 * Its usage should not break the terms in LICENSE.md.
 */
```

## License texts

- [GNU General Public License, version 3](LICENSE-OmniGS.txt) from the OmniGS LICENSE file
- [Gaussian Splatting license](LICENSE.md) referenced by the OmniGS header

The upstream notice applies to the corresponding upstream material. This attribution does not grant additional permissions or change the terms of other components.
