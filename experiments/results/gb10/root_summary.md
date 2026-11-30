# Root-finding results: results/gb10

## Convergence / accuracy (run to max|correction| < 2^-floor(0.75p))

`it` = iterations (cpu/mpc/fc, `*` = limit reached, `+` = stopped by the stagnation rule, not converged); `fwd` = forward error vs reference roots of the rounded-coefficient polynomial; `nres` = normalized residual; `maxres` = max|p(x_i)| (cu_fcomplex).

| problem | method | n | bits | log2(n!) | coeff inexact | it cpu/mpc/fc | fwd cpu | fwd mpc | fwd fc | nres cpu | nres mpc | nres fc | maxres fc | ref bits | ref ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wilkinson | aberth | 32 | 256 | 118 | 0 | 166+/113+/113+ | 2.1e-54 | 1.9e-54 | 1.9e-54 | 1.9e-78 | 3.6e-78 | 3.6e-78 | 5.2e-25 | 64 | 1 |
| wilkinson | aberth | 32 | 512 | 118 | 0 | 14/14/14 | 1.1e-131 | 4.3e-131 | 4.3e-131 | 1.8e-155 | 3.6e-155 | 3.6e-155 | 2.0e-102 | 64 | 1 |
| wilkinson | aberth | 32 | 1024 | 118 | 0 | 14/14/14 | 8.3e-286 | 1.7e-285 | 1.7e-285 | 1.3e-309 | 2.0e-309 | 2.0e-309 | 1.8e-256 | 64 | 1 |
| wilkinson | aberth | 64 | 256 | 296 | 11 | 144+/134+/134+ | 3.0e-30 | 8.1e-30 | 8.1e-30 | 1.5e-78 | 4.5e-78 | 4.5e-78 | 4.0e+48 | 2048 | 1 |
| wilkinson | aberth | 64 | 512 | 296 | 0 | 123+/126+/126+ | 4.1e-107 | 9.9e-107 | 9.9e-107 | 1.6e-155 | 3.6e-155 | 3.6e-155 | 3.6e-29 | 64 | 1 |
| wilkinson | aberth | 64 | 1024 | 296 | 0 | 24/24/24 | 2.7e-261 | 7.8e-261 | 7.8e-261 | 9.5e-310 | 4.2e-309 | 4.2e-309 | 1.4e-183 | 64 | 1 |
| wilkinson | aberth | 96 | 256 | 498 | 65 | 156+/349+/349+ | 9.6e-6 | 2.0e-5 | 2.0e-5 | 1.8e-78 | 3.9e-78 | 3.9e-78 | 1.6e+128 | 2048 | 1 |
| wilkinson | aberth | 96 | 512 | 498 | 0 | 144+/136+/136+ | 5.5e-83 | 1.7e-82 | 1.7e-82 | 1.1e-155 | 2.5e-155 | 2.5e-155 | 3.6e+51 | 64 | 1 |
| wilkinson | aberth | 96 | 1024 | 498 | 0 | 36/36/36 | 6.5e-237 | 2.8e-236 | 2.8e-236 | 1.2e-309 | 2.5e-309 | 2.5e-309 | 6.4e-104 | 64 | 1 |
| wilkinson | aberth | 128 | 256 | 716 | 101 | 208+/257+/257+ | 1.1e+1 | 9.5e+0 | 9.5e+0 | 3.4e-75 | 3.1e-78 | 3.1e-78 | 7.0e+213 | 2048 | 1 |
| wilkinson | aberth | 128 | 512 | 716 | 61 | 149+/155+/155+ | 1.9e-58 | 4.0e-58 | 4.0e-58 | 1.1e-155 | 2.5e-155 | 2.5e-155 | 2.6e+136 | 2048 | 1 |
| wilkinson | aberth | 128 | 1024 | 716 | 0 | 148+/148+/148+ | 1.1e-212 | 2.9e-212 | 2.9e-212 | 1.1e-309 | 2.0e-309 | 2.0e-309 | 3.6e-18 | 64 | 1 |
| wilkinson | aberth | 160 | 256 | 946 | 135 | 129+/117+/117+ | 1.6e+1 | 2.1e+1 | 2.1e+1 | 5.5e-76 | 9.5e-71 | 9.5e-71 | 1.6e+310 | 2048 | 1 |
| wilkinson | aberth | 160 | 512 | 946 | 101 | 196+/413+/413+ | 8.9e-34 | 1.7e-33 | 1.7e-33 | 1.0e-155 | 3.1e-155 | 3.1e-155 | 6.1e+224 | 2048 | 1 |
| wilkinson | aberth | 160 | 1024 | 946 | 0 | 155+/155+/155+ | 5.2e-188 | 9.5e-188 | 9.5e-188 | 8.3e-310 | 2.0e-309 | 2.0e-309 | 5.0e+70 | 64 | 1 |
| wilkinson | aberth | 192 | 256 | 1184 | 169 | 101+/102+/102+ | 4.1e+1 | 4.6e+1 | 4.6e+1 | 3.9e-77 | 2.3e-74 | 2.3e-74 | 6.2e+404 | 2048 | 1 |
| wilkinson | aberth | 192 | 512 | 1184 | 137 | 177+/188+/188+ | 2.5e-9 | 5.9e-9 | 5.9e-9 | 1.4e-155 | 2.2e-155 | 2.2e-155 | 4.0e+315 | 2048 | 1 |
| wilkinson | aberth | 192 | 1024 | 1184 | 40 | 236+/166+/166+ | 1.7e-163 | 3.1e-163 | 3.1e-163 | 7.0e-310 | 1.9e-309 | 1.9e-309 | 1.6e+161 | 4096 | 1 |
| wilkinson | sts | 32 | 256 | 118 | 0 | 134+/117+/134+ | 3.6e-55 | 2.4e-54 | 3.6e-55 | 2.4e-78 | 2.8e-78 | 2.4e-78 | 3.5e-25 | 64 | 1 |
| wilkinson | sts | 32 | 512 | 118 | 0 | 16/16/16 | 8.4e-132 | 4.3e-131 | 8.4e-132 | 1.3e-155 | 3.6e-155 | 1.3e-155 | 1.6e-102 | 64 | 1 |
| wilkinson | sts | 32 | 1024 | 118 | 0 | 17/17/17 | 5.5e-286 | 1.9e-285 | 5.5e-286 | 1.2e-309 | 3.1e-309 | 1.2e-309 | 1.9e-256 | 64 | 1 |
| wilkinson | sts | 64 | 256 | 296 | 11 | 205+/130+/205+ | 3.2e-30 | 1.2e-29 | 3.2e-30 | 1.9e-78 | 3.3e-78 | 1.9e-78 | 9.2e+47 | 2048 | 1 |
| wilkinson | sts | 64 | 512 | 296 | 0 | 127+/127+/127+ | 2.2e-107 | 7.1e-107 | 2.2e-107 | 1.3e-155 | 4.0e-155 | 1.3e-155 | 2.6e-29 | 64 | 1 |
| wilkinson | sts | 64 | 1024 | 296 | 0 | 27/27/27 | 1.7e-261 | 4.1e-261 | 1.7e-261 | 1.0e-309 | 1.9e-309 | 1.0e-309 | 1.4e-183 | 64 | 1 |
| wilkinson | sts | 96 | 256 | 498 | 65 | 199+/400*/199+ | 1.2e-5 | 1.6e-5 | 1.2e-5 | 1.1e-78 | 2.8e-78 | 1.1e-78 | 1.7e+128 | 2048 | 1 |
| wilkinson | sts | 96 | 512 | 498 | 0 | 140+/140+/140+ | 5.9e-83 | 3.8e-82 | 5.9e-83 | 1.1e-155 | 3.2e-155 | 1.1e-155 | 1.2e+51 | 64 | 1 |
| wilkinson | sts | 96 | 1024 | 498 | 0 | 41/41/41 | 8.4e-237 | 1.9e-236 | 8.4e-237 | 1.0e-309 | 2.2e-309 | 1.0e-309 | 1.8e-103 | 64 | 1 |
| wilkinson | sts | 128 | 256 | 716 | 101 | 101+/400*/101+ | 3.0e+0 | 7.2e+0 | 3.0e+0 | 1.8e-78 | 2.7e-78 | 1.8e-78 | 1.7e+213 | 2048 | 1 |
| wilkinson | sts | 128 | 512 | 716 | 61 | 248+/157+/248+ | 2.9e-58 | 4.9e-58 | 2.9e-58 | 1.5e-155 | 3.0e-155 | 1.5e-155 | 3.5e+135 | 2048 | 1 |
| wilkinson | sts | 128 | 1024 | 716 | 0 | 151+/151+/151+ | 2.5e-212 | 4.3e-212 | 2.5e-212 | 9.3e-310 | 2.0e-309 | 9.3e-310 | 4.5e-19 | 64 | 1 |
| wilkinson | sts | 160 | 256 | 946 | 135 | 143+/106+/143+ | 3.7e+0 | 2.3e+1 | 3.7e+0 | 1.0e-78 | 8.0e-76 | 1.0e-78 | 4.3e+305 | 2048 | 1 |
| wilkinson | sts | 160 | 512 | 946 | 101 | 167+/327+/167+ | 5.4e-34 | 1.3e-33 | 5.4e-34 | 1.5e-155 | 3.0e-155 | 1.5e-155 | 1.5e+224 | 2048 | 1 |
| wilkinson | sts | 160 | 1024 | 946 | 0 | 265+/169+/265+ | 4.3e-188 | 1.1e-187 | 4.3e-188 | 7.6e-310 | 2.1e-309 | 7.6e-310 | 1.4e+70 | 64 | 1 |
| wilkinson | sts | 192 | 256 | 1184 | 169 | 144+/103+/144+ | 1.6e+0 | 4.6e+1 | 1.6e+0 | 1.3e-78 | 9.8e-33 | 1.3e-78 | 4.2e+404 | 2048 | 1 |
| wilkinson | sts | 192 | 512 | 1184 | 137 | 206+/204+/206+ | 2.2e-9 | 5.4e-9 | 2.2e-9 | 1.0e-155 | 3.6e-155 | 1.0e-155 | 1.4e+315 | 2048 | 1 |
| wilkinson | sts | 192 | 1024 | 1184 | 40 | 181+/181+/181+ | 1.4e-163 | 4.1e-163 | 1.4e-163 | 9.1e-310 | 2.6e-309 | 9.1e-310 | 1.4e+161 | 4096 | 1 |
| chebyshev | aberth | 32 | 256 | 118 | 16 | 9/9/9 | 3.8e-73 | 5.5e-73 | 5.5e-73 | 1.9e-77 | 1.9e-77 | 1.9e-77 | 1.5e-76 | 2048 | 1 |
| chebyshev | aberth | 32 | 512 | 118 | 16 | 9/9/9 | 1.8e-150 | 6.9e-150 | 6.9e-150 | 1.9e-154 | 1.9e-154 | 1.9e-154 | 1.4e-153 | 2048 | 1 |
| chebyshev | aberth | 32 | 1024 | 118 | 16 | 10/10/10 | 8.1e-305 | 4.1e-304 | 4.1e-304 | 2.3e-308 | 2.3e-308 | 2.3e-308 | 2.1e-307 | 4096 | 1 |
| chebyshev | aberth | 64 | 256 | 296 | 32 | 15/15/15 | 2.0e-67 | 1.7e-67 | 1.7e-67 | 3.3e-77 | 7.8e-77 | 7.8e-77 | 6.8e-75 | 2048 | 1 |
| chebyshev | aberth | 64 | 512 | 296 | 32 | 15/15/15 | 6.5e-145 | 2.7e-144 | 2.7e-144 | 2.2e-154 | 1.8e-154 | 1.8e-154 | 3.3e-152 | 2048 | 1 |
| chebyshev | aberth | 64 | 1024 | 296 | 32 | 15/15/15 | 1.0e-298 | 1.6e-298 | 1.6e-298 | 2.0e-308 | 2.3e-308 | 2.3e-308 | 4.8e-306 | 4096 | 1 |
| chebyshev | aberth | 96 | 256 | 498 | 47 | 19/19/19 | 9.0e-62 | 3.2e-61 | 3.2e-61 | 7.1e-77 | 7.1e-77 | 7.1e-77 | 1.8e-73 | 2048 | 1 |
| chebyshev | aberth | 96 | 512 | 498 | 47 | 19/19/19 | 1.1e-138 | 2.2e-138 | 2.2e-138 | 6.5e-154 | 9.3e-154 | 9.3e-154 | 3.4e-150 | 2048 | 1 |
| chebyshev | aberth | 96 | 1024 | 498 | 47 | 20/20/20 | 7.7e-293 | 3.1e-292 | 3.1e-292 | 2.2e-308 | 2.3e-308 | 2.3e-308 | 2.5e-304 | 4096 | 1 |
| chebyshev | aberth | 128 | 256 | 716 | 64 | 125+/125+/125+ | 1.3e-55 | 1.5e-55 | 1.5e-55 | 1.1e-76 | 1.2e-76 | 1.2e-76 | 5.6e-72 | 2048 | 1 |
| chebyshev | aberth | 128 | 512 | 716 | 64 | 25/25/25 | 1.9e-132 | 2.3e-132 | 2.3e-132 | 8.2e-154 | 8.8e-154 | 8.8e-154 | 9.6e-149 | 2048 | 1 |
| chebyshev | aberth | 128 | 1024 | 716 | 64 | 25/25/25 | 8.9e-287 | 1.4e-286 | 1.4e-286 | 5.9e-308 | 6.0e-308 | 6.0e-308 | 1.6e-302 | 4096 | 1 |
| chebyshev | aberth | 160 | 256 | 946 | 80 | 151+/129+/129+ | 1.1e-49 | 2.6e-49 | 2.6e-49 | 3.7e-77 | 3.7e-77 | 3.7e-77 | 3.0e-69 | 2048 | 1 |
| chebyshev | aberth | 160 | 512 | 946 | 80 | 30/30/30 | 1.1e-126 | 2.6e-126 | 2.6e-126 | 9.6e-154 | 1.5e-153 | 1.5e-153 | 1.5e-146 | 2048 | 1 |
| chebyshev | aberth | 160 | 1024 | 946 | 80 | 30/30/30 | 1.0e-280 | 2.8e-280 | 2.8e-280 | 9.4e-308 | 9.8e-308 | 9.8e-308 | 1.3e-300 | 4096 | 1 |
| chebyshev | aberth | 192 | 256 | 1184 | 95 | 229+/135+/135+ | 1.4e-43 | 2.4e-43 | 2.4e-43 | 1.2e-76 | 1.3e-76 | 1.3e-76 | 5.5e-68 | 2048 | 1 |
| chebyshev | aberth | 192 | 512 | 1184 | 95 | 35/35/35 | 1.9e-120 | 4.0e-120 | 4.0e-120 | 1.0e-153 | 2.1e-153 | 2.1e-153 | 5.8e-145 | 2048 | 1 |
| chebyshev | aberth | 192 | 1024 | 1184 | 95 | 35/35/35 | 1.1e-274 | 1.4e-274 | 1.4e-274 | 9.4e-308 | 1.4e-307 | 1.4e-307 | 1.4e-298 | 4096 | 1 |
| chebyshev | sts | 32 | 256 | 118 | 16 | 10/10/10 | 4.4e-73 | 7.6e-73 | 4.4e-73 | 1.8e-77 | 1.8e-77 | 1.8e-77 | 1.2e-76 | 2048 | 1 |
| chebyshev | sts | 32 | 512 | 118 | 16 | 11/11/11 | 2.1e-150 | 4.0e-150 | 2.1e-150 | 2.0e-154 | 1.9e-154 | 2.0e-154 | 2.5e-154 | 2048 | 1 |
| chebyshev | sts | 32 | 1024 | 118 | 16 | 11/11/11 | 2.1e-304 | 4.1e-304 | 2.1e-304 | 2.3e-308 | 2.3e-308 | 2.3e-308 | 5.5e-308 | 4096 | 1 |
| chebyshev | sts | 64 | 256 | 296 | 32 | 16/16/16 | 1.9e-67 | 6.5e-67 | 1.9e-67 | 3.3e-77 | 7.8e-77 | 3.3e-77 | 1.5e-75 | 2048 | 1 |
| chebyshev | sts | 64 | 512 | 296 | 32 | 17/17/17 | 1.8e-144 | 2.5e-144 | 1.8e-144 | 1.8e-154 | 1.8e-154 | 1.8e-154 | 3.0e-152 | 2048 | 1 |
| chebyshev | sts | 64 | 1024 | 296 | 32 | 17/17/17 | 7.1e-299 | 2.0e-298 | 7.1e-299 | 2.0e-308 | 2.3e-308 | 2.0e-308 | 4.9e-307 | 4096 | 1 |
| chebyshev | sts | 96 | 256 | 498 | 47 | 22/22/22 | 9.7e-62 | 1.9e-61 | 9.7e-62 | 7.1e-77 | 7.1e-77 | 7.1e-77 | 9.1e-74 | 2048 | 1 |
| chebyshev | sts | 96 | 512 | 498 | 47 | 22/22/22 | 1.0e-138 | 2.2e-138 | 1.0e-138 | 6.5e-154 | 6.5e-154 | 6.5e-154 | 1.8e-150 | 2048 | 1 |
| chebyshev | sts | 96 | 1024 | 498 | 47 | 22/22/22 | 8.8e-293 | 2.2e-292 | 8.8e-293 | 2.2e-308 | 2.3e-308 | 2.2e-308 | 1.3e-304 | 4096 | 1 |
| chebyshev | sts | 128 | 256 | 716 | 64 | 164+/129+/164+ | 1.4e-55 | 1.6e-55 | 1.4e-55 | 1.1e-76 | 1.2e-76 | 1.1e-76 | 7.5e-72 | 2048 | 1 |
| chebyshev | sts | 128 | 512 | 716 | 64 | 27/27/27 | 1.5e-132 | 2.5e-132 | 1.5e-132 | 8.2e-154 | 1.3e-153 | 8.2e-154 | 6.1e-149 | 2048 | 1 |
| chebyshev | sts | 128 | 1024 | 716 | 64 | 27/27/27 | 1.1e-286 | 2.2e-286 | 1.1e-286 | 5.9e-308 | 6.0e-308 | 5.9e-308 | 9.0e-303 | 4096 | 1 |
| chebyshev | sts | 160 | 256 | 946 | 80 | 168+/134+/168+ | 1.4e-49 | 3.2e-49 | 1.4e-49 | 3.7e-77 | 3.7e-77 | 3.7e-77 | 1.3e-69 | 2048 | 1 |
| chebyshev | sts | 160 | 512 | 946 | 80 | 32/32/32 | 7.1e-127 | 2.9e-126 | 7.1e-127 | 9.6e-154 | 1.0e-153 | 9.6e-154 | 1.8e-146 | 2048 | 1 |
| chebyshev | sts | 160 | 1024 | 946 | 80 | 32/32/32 | 1.1e-280 | 1.7e-280 | 1.1e-280 | 9.4e-308 | 9.8e-308 | 9.4e-308 | 3.2e-301 | 4096 | 1 |
| chebyshev | sts | 192 | 256 | 1184 | 95 | 175+/139+/175+ | 2.1e-43 | 2.2e-43 | 2.1e-43 | 1.2e-76 | 1.3e-76 | 1.2e-76 | 8.9e-68 | 2048 | 1 |
| chebyshev | sts | 192 | 512 | 1184 | 95 | 35/35/35 | 1.2e-120 | 1.2e-120 | 1.2e-120 | 1.0e-153 | 1.0e-153 | 1.0e-153 | 2.2e-145 | 2048 | 1 |
| chebyshev | sts | 192 | 1024 | 1184 | 95 | 35/35/35 | 5.7e-275 | 1.1e-274 | 5.7e-275 | 9.3e-308 | 1.4e-307 | 9.3e-308 | 3.3e-299 | 4096 | 1 |

## Time to solution [s] (all three implementations converged)

| problem | method | n | bits | CPU best [s] | CPU cfg | it | cu_mpc [s] | it | cu_fc [s] | it | fwd cpu | fwd mpc | fwd fc | CPU/fc | CPU/mpc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wilkinson | aberth | 32 | 512 | 0.0067 | big10_bound | 14 | 0.0540 | 14 | 0.0066 | 14 | 1.1e-131 | 4.3e-131 | 4.3e-131 | 1.02 | 0.12 |
| wilkinson | aberth | 32 | 1024 | 0.0113 | big10_bound | 14 | 0.0921 | 14 | 0.0172 | 14 | 8.3e-286 | 1.7e-285 | 1.7e-285 | 0.66 | 0.12 |
| wilkinson | aberth | 64 | 1024 | 0.0725 | big10_bound | 24 | 0.2724 | 24 | 0.0430 | 24 | 2.7e-261 | 7.8e-261 | 7.8e-261 | 1.69 | 0.27 |
| wilkinson | aberth | 96 | 1024 | 0.2709 | big10_bound | 36 | 0.5773 | 36 | 0.0824 | 36 | 6.5e-237 | 2.8e-236 | 2.8e-236 | 3.29 | 0.47 |
| wilkinson | sts | 32 | 512 | 0.0088 | big10_bound | 16 | 0.3997 | 16 | 0.0857 | 16 | 8.4e-132 | 4.3e-131 | 8.4e-132 | 0.10 | 0.02 |
| wilkinson | sts | 32 | 1024 | 0.0278 | big10_bound | 17 | 0.7340 | 17 | 0.2443 | 17 | 5.5e-286 | 1.9e-285 | 5.5e-286 | 0.11 | 0.04 |
| wilkinson | sts | 64 | 1024 | 0.1325 | big10_bound | 27 | 1.5410 | 27 | 0.7635 | 27 | 1.7e-261 | 4.1e-261 | 1.7e-261 | 0.17 | 0.09 |
| wilkinson | sts | 96 | 1024 | 0.4001 | all20_bound | 41 | 2.7620 | 41 | 1.7459 | 41 | 8.4e-237 | 1.9e-236 | 8.4e-237 | 0.23 | 0.14 |
| chebyshev | aberth | 32 | 256 | 0.0043 | all20_bound | 9 | 0.0229 | 9 | 0.0021 | 9 | 3.8e-73 | 5.5e-73 | 5.5e-73 | 2.02 | 0.19 |
| chebyshev | aberth | 32 | 512 | 0.0037 | big10_bound | 9 | 0.0278 | 9 | 0.0040 | 9 | 1.8e-150 | 6.9e-150 | 6.9e-150 | 0.94 | 0.13 |
| chebyshev | aberth | 32 | 1024 | 0.0109 | big10_bound | 10 | 0.0489 | 10 | 0.0113 | 10 | 8.1e-305 | 4.1e-304 | 4.1e-304 | 0.96 | 0.22 |
| chebyshev | aberth | 64 | 256 | 0.0309 | all20_unbound | 15 | 0.0627 | 15 | 0.0045 | 15 | 2.0e-67 | 1.7e-67 | 1.7e-67 | 6.91 | 0.49 |
| chebyshev | aberth | 64 | 512 | 0.0443 | big10_bound | 15 | 0.0789 | 15 | 0.0089 | 15 | 6.5e-145 | 2.7e-144 | 2.7e-144 | 4.97 | 0.56 |
| chebyshev | aberth | 64 | 1024 | 0.0617 | all20_unbound | 15 | 0.1286 | 15 | 0.0236 | 15 | 1.0e-298 | 1.6e-298 | 1.6e-298 | 2.62 | 0.48 |
| chebyshev | aberth | 96 | 256 | 0.0808 | big10_bound | 19 | 0.0977 | 19 | 0.0066 | 19 | 9.0e-62 | 3.2e-61 | 3.2e-61 | 12.17 | 0.83 |
| chebyshev | aberth | 96 | 512 | 0.0942 | all20_bound | 19 | 0.1244 | 19 | 0.0133 | 19 | 1.1e-138 | 2.2e-138 | 2.2e-138 | 7.10 | 0.76 |
| chebyshev | aberth | 96 | 1024 | 0.1483 | big10_bound | 20 | 0.2372 | 20 | 0.0370 | 20 | 7.7e-293 | 3.1e-292 | 3.1e-292 | 4.01 | 0.63 |
| chebyshev | aberth | 128 | 512 | 0.1972 | all20_bound | 25 | 0.2455 | 25 | 0.0210 | 25 | 1.9e-132 | 2.3e-132 | 2.3e-132 | 9.39 | 0.80 |
| chebyshev | aberth | 128 | 1024 | 0.2977 | big10_bound | 25 | 0.4517 | 25 | 0.0608 | 25 | 8.9e-287 | 1.4e-286 | 1.4e-286 | 4.90 | 0.66 |
| chebyshev | aberth | 160 | 512 | 0.3170 | all20_bound | 30 | 0.3789 | 30 | 0.0287 | 30 | 1.1e-126 | 2.6e-126 | 2.6e-126 | 11.03 | 0.84 |
| chebyshev | aberth | 160 | 1024 | 0.4485 | big10_bound | 30 | 0.7644 | 30 | 0.0865 | 30 | 1.0e-280 | 2.8e-280 | 2.8e-280 | 5.19 | 0.59 |
| chebyshev | aberth | 192 | 512 | 0.5237 | all20_unbound | 35 | 0.5633 | 35 | 0.0381 | 35 | 1.9e-120 | 4.0e-120 | 4.0e-120 | 13.74 | 0.93 |
| chebyshev | aberth | 192 | 1024 | 0.7916 | all20_bound | 35 | 1.1776 | 35 | 0.1203 | 35 | 1.1e-274 | 1.4e-274 | 1.4e-274 | 6.58 | 0.67 |
| chebyshev | sts | 32 | 256 | 0.0036 | big10_bound | 10 | 0.1616 | 10 | 0.0221 | 10 | 4.4e-73 | 7.6e-73 | 4.4e-73 | 0.16 | 0.02 |
| chebyshev | sts | 32 | 512 | 0.0062 | big10_bound | 11 | 0.2662 | 11 | 0.0625 | 11 | 2.1e-150 | 4.0e-150 | 2.1e-150 | 0.10 | 0.02 |
| chebyshev | sts | 32 | 1024 | 0.0200 | all20_unbound | 11 | 0.4620 | 11 | 0.1636 | 11 | 2.1e-304 | 4.1e-304 | 2.1e-304 | 0.12 | 0.04 |
| chebyshev | sts | 64 | 256 | 0.0190 | big10_bound | 16 | 0.4285 | 16 | 0.0676 | 16 | 1.9e-67 | 6.5e-67 | 1.9e-67 | 0.28 | 0.04 |
| chebyshev | sts | 64 | 512 | 0.0327 | big10_bound | 17 | 0.6159 | 17 | 0.1882 | 17 | 1.8e-144 | 2.5e-144 | 1.8e-144 | 0.17 | 0.05 |
| chebyshev | sts | 64 | 1024 | 0.0838 | all20_unbound | 17 | 1.0070 | 17 | 0.5057 | 17 | 7.1e-299 | 2.0e-298 | 7.1e-299 | 0.17 | 0.08 |
| chebyshev | sts | 96 | 256 | 0.0550 | big10_bound | 22 | 0.5950 | 22 | 0.1326 | 22 | 9.7e-62 | 1.9e-61 | 9.7e-62 | 0.42 | 0.09 |
| chebyshev | sts | 96 | 512 | 0.1043 | big10_bound | 22 | 0.7861 | 22 | 0.3330 | 22 | 1.0e-138 | 2.2e-138 | 1.0e-138 | 0.31 | 0.13 |
| chebyshev | sts | 96 | 1024 | 0.2125 | all20_bound | 22 | 1.2861 | 22 | 1.0031 | 22 | 8.8e-293 | 2.2e-292 | 8.8e-293 | 0.21 | 0.17 |
| chebyshev | sts | 128 | 512 | 0.2019 | big10_bound | 27 | 1.3248 | 27 | 0.5682 | 27 | 1.5e-132 | 2.5e-132 | 1.5e-132 | 0.36 | 0.15 |
| chebyshev | sts | 128 | 1024 | 0.4341 | big10_bound | 27 | 2.1485 | 27 | 1.6572 | 27 | 1.1e-286 | 2.2e-286 | 1.1e-286 | 0.26 | 0.20 |
| chebyshev | sts | 160 | 512 | 0.3373 | big10_bound | 32 | 1.8189 | 32 | 0.7812 | 32 | 7.1e-127 | 2.9e-126 | 7.1e-127 | 0.43 | 0.19 |
| chebyshev | sts | 160 | 1024 | 0.7742 | all20_bound | 32 | 2.9270 | 32 | 2.2835 | 32 | 1.1e-280 | 1.7e-280 | 1.1e-280 | 0.34 | 0.26 |
| chebyshev | sts | 192 | 512 | 0.5620 | big10_bound | 35 | 2.3350 | 35 | 1.0190 | 35 | 1.2e-120 | 1.2e-120 | 1.2e-120 | 0.55 | 0.24 |
| chebyshev | sts | 192 | 1024 | 1.2122 | all20_unbound | 35 | 3.7155 | 35 | 2.9926 | 35 | 5.7e-275 | 1.1e-274 | 5.7e-275 | 0.41 | 0.33 |

## Throughput: time per iteration [ms] (fixed iteration count, minimum of the repetitions)

CPU = fastest thread configuration for the case; speedup = CPU / GPU.

| problem | method | n | bits | CPU best | CPU cfg | all CPU cfgs (ms/it) | cu_mpc | cu_fc | speedup mpc | speedup fc |
|---|---|---|---|---|---|---|---|---|---|---|
| chebyshev | aberth | 32 | 128 | 0.307 | big10_bound | all20_unbound 0.322; all20_bound 0.307; big10_bound 0.307 | 2.328 | 0.160 | 0.13 | 1.91 |
| chebyshev | aberth | 32 | 256 | 0.455 | all20_unbound | all20_unbound 0.455; all20_bound 0.475; big10_bound 0.508 | 2.544 | 0.227 | 0.18 | 2.01 |
| chebyshev | aberth | 32 | 512 | 0.489 | all20_unbound | all20_unbound 0.489; all20_bound 0.556; big10_bound 0.607 | 3.170 | 0.437 | 0.15 | 1.12 |
| chebyshev | aberth | 32 | 1024 | 0.736 | all20_bound | all20_unbound 0.750; all20_bound 0.736; big10_bound 0.835 | 5.105 | 1.126 | 0.14 | 0.65 |
| chebyshev | aberth | 64 | 128 | 0.965 | big10_bound | all20_unbound 1.617; all20_bound 1.688; big10_bound 0.965 | 3.224 | 0.203 | 0.30 | 4.75 |
| chebyshev | aberth | 64 | 256 | 1.990 | big10_bound | all20_unbound 2.017; all20_bound 3.282; big10_bound 1.990 | 4.381 | 0.298 | 0.45 | 6.67 |
| chebyshev | aberth | 64 | 1024 | 2.778 | big10_bound | all20_unbound 5.187; all20_bound 4.553; big10_bound 2.778 | 10.698 | 1.612 | 0.26 | 1.72 |
| chebyshev | aberth | 96 | 128 | 3.293 | big10_bound | all20_unbound 3.871; all20_bound 3.794; big10_bound 3.293 | 3.870 | 0.238 | 0.85 | 13.82 |
| chebyshev | aberth | 96 | 256 | 3.096 | big10_bound | all20_unbound 4.432; all20_bound 4.696; big10_bound 3.096 | 5.192 | 0.348 | 0.60 | 8.91 |
| chebyshev | aberth | 96 | 512 | 5.227 | all20_bound | all20_unbound 6.072; all20_bound 5.227; big10_bound 5.734 | 6.611 | 0.700 | 0.79 | 7.47 |
| chebyshev | aberth | 96 | 1024 | 7.765 | all20_bound | all20_unbound 8.297; all20_bound 7.765; big10_bound 7.777 | 11.848 | 1.840 | 0.66 | 4.22 |
| chebyshev | aberth | 128 | 128 | 5.822 | all20_bound | all20_unbound 6.075; all20_bound 5.822; big10_bound 5.856 | 5.658 | 0.268 | 1.03 | 21.71 |
| chebyshev | aberth | 128 | 256 | 6.581 | all20_unbound | all20_unbound 6.581; all20_bound 6.627; big10_bound 6.850 | 7.594 | 0.399 | 0.87 | 16.50 |
| chebyshev | aberth | 128 | 1024 | 11.494 | big10_bound | all20_unbound 11.753; all20_bound 11.924; big10_bound 11.494 | 18.057 | 2.281 | 0.64 | 5.04 |
| chebyshev | aberth | 160 | 128 | 5.140 | big10_bound | all20_unbound 8.098; all20_bound 7.618; big10_bound 5.140 | 6.877 | 0.302 | 0.75 | 17.03 |
| chebyshev | aberth | 160 | 256 | 8.785 | big10_bound | all20_unbound 9.026; all20_bound 9.036; big10_bound 8.785 | 9.363 | 0.450 | 0.94 | 19.53 |
| chebyshev | aberth | 160 | 1024 | 14.771 | big10_bound | all20_unbound 16.606; all20_bound 16.018; big10_bound 14.771 | 25.288 | 2.759 | 0.58 | 5.35 |
| chebyshev | aberth | 192 | 128 | 10.918 | all20_bound | all20_unbound 11.207; all20_bound 10.918; big10_bound 12.357 | 8.660 | 0.337 | 1.26 | 32.43 |
| chebyshev | aberth | 192 | 256 | 10.843 | big10_bound | all20_unbound 12.645; all20_bound 11.403; big10_bound 10.843 | 11.842 | 0.500 | 0.92 | 21.68 |
| chebyshev | aberth | 192 | 512 | 14.281 | all20_bound | all20_unbound 14.399; all20_bound 14.281; big10_bound 15.708 | 16.078 | 1.059 | 0.89 | 13.48 |
| chebyshev | aberth | 192 | 1024 | 22.583 | all20_bound | all20_unbound 23.047; all20_bound 22.583; big10_bound 23.493 | 33.580 | 3.283 | 0.67 | 6.88 |
| wilkinson | aberth | 32 | 128 | 0.313 | all20_bound | all20_unbound 0.338; all20_bound 0.313; big10_bound 0.316 | 2.447 | 0.165 | 0.13 | 1.89 |
| wilkinson | aberth | 32 | 256 | 0.395 | big10_bound | all20_unbound 0.430; all20_bound 0.426; big10_bound 0.395 | 3.198 | 0.240 | 0.12 | 1.65 |
| wilkinson | aberth | 32 | 512 | 0.575 | big10_bound | all20_unbound 0.661; all20_bound 0.619; big10_bound 0.575 | 4.137 | 0.473 | 0.14 | 1.22 |
| wilkinson | aberth | 32 | 1024 | 0.919 | big10_bound | all20_unbound 1.634; all20_bound 1.684; big10_bound 0.919 | 7.185 | 1.245 | 0.13 | 0.74 |
| wilkinson | aberth | 64 | 128 | 0.970 | big10_bound | all20_unbound 1.411; all20_bound 1.760; big10_bound 0.970 | 3.373 | 0.201 | 0.29 | 4.84 |
| wilkinson | aberth | 64 | 256 | 1.132 | big10_bound | all20_unbound 1.641; all20_bound 2.093; big10_bound 1.132 | 4.631 | 0.296 | 0.24 | 3.82 |
| wilkinson | aberth | 64 | 1024 | 2.612 | big10_bound | all20_unbound 3.673; all20_bound 4.015; big10_bound 2.612 | 10.085 | 1.747 | 0.26 | 1.50 |
| wilkinson | aberth | 96 | 128 | 2.398 | big10_bound | all20_unbound 3.295; all20_bound 3.542; big10_bound 2.398 | 4.079 | 0.231 | 0.59 | 10.38 |
| wilkinson | aberth | 96 | 256 | 3.512 | big10_bound | all20_unbound 4.306; all20_bound 4.183; big10_bound 3.512 | 5.654 | 0.353 | 0.62 | 9.94 |
| wilkinson | aberth | 96 | 512 | 4.003 | all20_bound | all20_unbound 4.657; all20_bound 4.003; big10_bound 4.657 | 7.083 | 0.726 | 0.57 | 5.52 |
| wilkinson | aberth | 96 | 1024 | 7.094 | big10_bound | all20_unbound 7.658; all20_bound 7.273; big10_bound 7.094 | 12.104 | 1.958 | 0.59 | 3.62 |
| wilkinson | aberth | 128 | 128 | 4.064 | big10_bound | all20_unbound 5.544; all20_bound 5.641; big10_bound 4.064 | 5.622 | 0.266 | 0.72 | 15.29 |
| wilkinson | aberth | 128 | 256 | 6.668 | all20_bound | all20_unbound 6.775; all20_bound 6.668; big10_bound 6.810 | 7.589 | 0.394 | 0.88 | 16.92 |
| wilkinson | aberth | 128 | 1024 | 10.870 | big10_bound | all20_unbound 12.142; all20_bound 11.901; big10_bound 10.870 | 17.827 | 2.340 | 0.61 | 4.65 |
| wilkinson | aberth | 160 | 128 | 7.379 | all20_bound | all20_unbound 7.770; all20_bound 7.379; big10_bound 8.903 | 7.073 | 0.300 | 1.04 | 24.60 |
| wilkinson | aberth | 160 | 256 | 6.147 | big10_bound | all20_unbound 9.063; all20_bound 8.511; big10_bound 6.147 | 9.756 | 0.450 | 0.63 | 13.65 |
| wilkinson | aberth | 160 | 1024 | 15.996 | all20_bound | all20_unbound 16.586; all20_bound 15.996; big10_bound 16.881 | 25.357 | 2.863 | 0.63 | 5.59 |
| wilkinson | aberth | 192 | 128 | 10.752 | all20_bound | all20_unbound 11.256; all20_bound 10.752; big10_bound 11.191 | 8.623 | 0.336 | 1.25 | 32.00 |
| wilkinson | aberth | 192 | 256 | 11.438 | all20_bound | all20_unbound 12.468; all20_bound 11.438; big10_bound 12.895 | 11.936 | 0.501 | 0.96 | 22.83 |
| wilkinson | aberth | 192 | 512 | 14.293 | all20_bound | all20_unbound 14.575; all20_bound 14.293; big10_bound 15.373 | 16.102 | 1.080 | 0.89 | 13.23 |
| wilkinson | aberth | 192 | 1024 | 21.965 | big10_bound | all20_unbound 23.474; all20_bound 22.467; big10_bound 21.965 | 32.980 | 3.368 | 0.67 | 6.52 |
| chebyshev | sts | 32 | 128 | 0.292 | big10_bound | all20_unbound 0.894; all20_bound 0.313; big10_bound 0.292 | 15.579 | 1.342 | 0.02 | 0.22 |
| chebyshev | sts | 32 | 256 | 0.357 | big10_bound | all20_unbound 0.432; all20_bound 0.480; big10_bound 0.357 | 16.244 | 2.303 | 0.02 | 0.16 |
| chebyshev | sts | 32 | 512 | 0.551 | big10_bound | all20_unbound 0.876; all20_bound 1.451; big10_bound 0.551 | 25.550 | 5.802 | 0.02 | 0.09 |
| chebyshev | sts | 32 | 1024 | 1.730 | all20_bound | all20_unbound 2.120; all20_bound 1.730; big10_bound 1.843 | 46.260 | 15.144 | 0.04 | 0.11 |
| chebyshev | sts | 64 | 128 | 0.976 | big10_bound | all20_unbound 1.765; all20_bound 1.907; big10_bound 0.976 | 21.086 | 2.301 | 0.05 | 0.42 |
| chebyshev | sts | 64 | 256 | 1.187 | big10_bound | all20_unbound 1.604; all20_bound 2.006; big10_bound 1.187 | 26.072 | 3.863 | 0.05 | 0.31 |
| chebyshev | sts | 64 | 1024 | 4.802 | big10_bound | all20_unbound 4.993; all20_bound 5.749; big10_bound 4.802 | 53.587 | 27.230 | 0.09 | 0.18 |
| chebyshev | sts | 96 | 128 | 2.044 | big10_bound | all20_unbound 3.035; all20_bound 2.832; big10_bound 2.044 | 21.760 | 3.033 | 0.09 | 0.67 |
| chebyshev | sts | 96 | 256 | 2.734 | big10_bound | all20_unbound 3.623; all20_bound 3.156; big10_bound 2.734 | 26.633 | 4.849 | 0.10 | 0.56 |
| chebyshev | sts | 96 | 512 | 4.887 | all20_bound | all20_unbound 4.906; all20_bound 4.887; big10_bound 4.915 | 34.852 | 12.473 | 0.14 | 0.39 |
| chebyshev | sts | 96 | 1024 | 9.313 | big10_bound | all20_unbound 10.032; all20_bound 9.789; big10_bound 9.313 | 55.381 | 35.892 | 0.17 | 0.26 |
| chebyshev | sts | 128 | 128 | 3.662 | big10_bound | all20_unbound 4.887; all20_bound 4.752; big10_bound 3.662 | 31.235 | 3.958 | 0.12 | 0.93 |
| chebyshev | sts | 128 | 256 | 4.440 | big10_bound | all20_unbound 5.737; all20_bound 5.564; big10_bound 4.440 | 37.932 | 6.405 | 0.12 | 0.69 |
| chebyshev | sts | 128 | 1024 | 16.323 | big10_bound | all20_unbound 16.333; all20_bound 17.604; big10_bound 16.323 | 75.342 | 50.174 | 0.22 | 0.33 |
| chebyshev | sts | 160 | 128 | 5.394 | big10_bound | all20_unbound 6.534; all20_bound 5.931; big10_bound 5.394 | 36.853 | 4.830 | 0.15 | 1.12 |
| chebyshev | sts | 160 | 256 | 6.663 | big10_bound | all20_unbound 7.852; all20_bound 7.797; big10_bound 6.663 | 44.055 | 7.816 | 0.15 | 0.85 |
| chebyshev | sts | 160 | 1024 | 24.174 | all20_bound | all20_unbound 24.234; all20_bound 24.174; big10_bound 24.881 | 89.183 | 59.916 | 0.27 | 0.40 |
| chebyshev | sts | 192 | 128 | 8.779 | big10_bound | all20_unbound 9.196; all20_bound 8.971; big10_bound 8.779 | 41.411 | 5.724 | 0.21 | 1.53 |
| chebyshev | sts | 192 | 256 | 10.522 | big10_bound | all20_unbound 11.306; all20_bound 10.940; big10_bound 10.522 | 50.050 | 9.529 | 0.21 | 1.10 |
| chebyshev | sts | 192 | 512 | 16.011 | all20_bound | all20_unbound 16.106; all20_bound 16.011; big10_bound 16.043 | 66.272 | 24.930 | 0.24 | 0.64 |
| chebyshev | sts | 192 | 1024 | 35.030 | all20_unbound | all20_unbound 35.030; all20_bound 35.534; big10_bound 36.992 | 105.135 | 73.793 | 0.33 | 0.47 |
| wilkinson | sts | 32 | 128 | 0.278 | big10_bound | all20_unbound 0.298; all20_bound 0.299; big10_bound 0.278 | 14.502 | 1.278 | 0.02 | 0.22 |
| wilkinson | sts | 32 | 256 | 0.348 | big10_bound | all20_unbound 0.476; all20_bound 0.469; big10_bound 0.348 | 17.828 | 2.102 | 0.02 | 0.17 |
| wilkinson | sts | 32 | 512 | 0.544 | big10_bound | all20_unbound 0.775; all20_bound 0.815; big10_bound 0.544 | 23.475 | 5.168 | 0.02 | 0.11 |
| wilkinson | sts | 32 | 1024 | 1.365 | big10_bound | all20_unbound 2.024; all20_bound 2.031; big10_bound 1.365 | 38.602 | 14.068 | 0.04 | 0.10 |
| wilkinson | sts | 64 | 128 | 0.950 | big10_bound | all20_unbound 1.578; all20_bound 1.813; big10_bound 0.950 | 21.102 | 2.178 | 0.05 | 0.44 |
| wilkinson | sts | 64 | 256 | 1.161 | big10_bound | all20_unbound 1.524; all20_bound 1.921; big10_bound 1.161 | 26.038 | 3.489 | 0.04 | 0.33 |
| wilkinson | sts | 64 | 1024 | 4.744 | big10_bound | all20_unbound 4.759; all20_bound 5.682; big10_bound 4.744 | 52.176 | 25.360 | 0.09 | 0.19 |
| wilkinson | sts | 96 | 128 | 2.020 | big10_bound | all20_unbound 3.010; all20_bound 2.608; big10_bound 2.020 | 22.900 | 3.103 | 0.09 | 0.65 |
| wilkinson | sts | 96 | 256 | 3.116 | big10_bound | all20_unbound 3.517; all20_bound 3.389; big10_bound 3.116 | 28.053 | 4.961 | 0.11 | 0.63 |
| wilkinson | sts | 96 | 512 | 4.192 | big10_bound | all20_unbound 4.986; all20_bound 4.931; big10_bound 4.192 | 36.883 | 12.613 | 0.11 | 0.33 |
| wilkinson | sts | 96 | 1024 | 9.606 | big10_bound | all20_unbound 9.830; all20_bound 9.664; big10_bound 9.606 | 58.737 | 36.639 | 0.16 | 0.26 |
| wilkinson | sts | 128 | 128 | 3.498 | big10_bound | all20_unbound 4.541; all20_bound 4.623; big10_bound 3.498 | 31.188 | 4.087 | 0.11 | 0.86 |
| wilkinson | sts | 128 | 256 | 4.449 | big10_bound | all20_unbound 5.819; all20_bound 5.565; big10_bound 4.449 | 37.974 | 6.551 | 0.12 | 0.68 |
| wilkinson | sts | 128 | 1024 | 15.997 | big10_bound | all20_unbound 16.530; all20_bound 17.535; big10_bound 15.997 | 76.357 | 49.771 | 0.21 | 0.32 |
| wilkinson | sts | 160 | 128 | 5.225 | big10_bound | all20_unbound 6.601; all20_bound 6.175; big10_bound 5.225 | 36.960 | 4.859 | 0.14 | 1.08 |
| wilkinson | sts | 160 | 256 | 6.466 | big10_bound | all20_unbound 7.614; all20_bound 7.831; big10_bound 6.466 | 44.989 | 7.965 | 0.14 | 0.81 |
| wilkinson | sts | 160 | 1024 | 24.226 | all20_unbound | all20_unbound 24.226; all20_bound 24.429; big10_bound 24.646 | 92.242 | 62.447 | 0.26 | 0.39 |
| wilkinson | sts | 192 | 128 | 8.461 | big10_bound | all20_unbound 9.103; all20_bound 8.941; big10_bound 8.461 | 41.261 | 5.903 | 0.21 | 1.43 |
| wilkinson | sts | 192 | 256 | 9.973 | big10_bound | all20_unbound 11.144; all20_bound 10.959; big10_bound 9.973 | 50.887 | 9.381 | 0.20 | 1.06 |
| wilkinson | sts | 192 | 512 | 15.354 | big10_bound | all20_unbound 16.257; all20_bound 15.983; big10_bound 15.354 | 67.146 | 24.696 | 0.23 | 0.62 |
| wilkinson | sts | 192 | 1024 | 34.759 | all20_unbound | all20_unbound 34.759; all20_bound 35.199; big10_bound 36.802 | 106.723 | 74.750 | 0.33 | 0.47 |

Fastest CPU configuration, number of cases: all20_bound: 19, all20_unbound: 6, big10_bound: 59

## Sensitivity to the initial values: iterations with the conjugate-symmetric circle (angles 2pi(i+1/2)/n, as in the submitted version)

| problem | method | n | bits | it cpu/mpc/fc (symmetric) | it cpu/mpc/fc (asymmetric, main runs) |
|---|---|---|---|---|---|
| chebyshev | aberth | 32 | 256 | 30/98/98 | 9/9/9 |
| chebyshev | aberth | 32 | 512 | 31/187/187 | 9/9/9 |
| chebyshev | aberth | 32 | 1024 | 32/370/370 | 10/10/10 |
| chebyshev | aberth | 64 | 256 | 32/92/92 | 15/15/15 |
| chebyshev | aberth | 64 | 512 | 31/183/183 | 15/15/15 |
| chebyshev | aberth | 64 | 1024 | 33/364/364 | 15/15/15 |
| chebyshev | aberth | 96 | 256 | 33/90/90 | 19/19/19 |
| chebyshev | aberth | 96 | 512 | 34/180/180 | 19/19/19 |
| chebyshev | aberth | 96 | 1024 | 34/364/364 | 20/20/20 |
| chebyshev | aberth | 128 | 512 | 38/175/175 | 25/25/25 |
| chebyshev | aberth | 128 | 1024 | 39/358/358 | 25/25/25 |
| chebyshev | aberth | 160 | 512 | 40/172/172 | 30/30/30 |
| chebyshev | aberth | 160 | 1024 | 43/355/355 | 30/30/30 |
| chebyshev | aberth | 192 | 512 | 47/168/168 | 35/35/35 |
| chebyshev | aberth | 192 | 1024 | 48/352/352 | 35/35/35 |
| wilkinson | aberth | 32 | 512 | 28/173/173 | 14/14/14 |
| wilkinson | aberth | 32 | 1024 | 27/356/356 | 14/14/14 |
| wilkinson | aberth | 64 | 1024 | 34/328/328 | 24/24/24 |
| wilkinson | aberth | 96 | 1024 | 41/313/313 | 36/36/36 |
| chebyshev | sts | 32 | 256 | 15/15/15 | 10/10/10 |
| chebyshev | sts | 32 | 512 | 23/23/23 | 11/11/11 |
| chebyshev | sts | 32 | 1024 | 38/38/38 | 11/11/11 |
| chebyshev | sts | 64 | 256 | 19/19/19 | 16/16/16 |
| chebyshev | sts | 64 | 512 | 26/26/26 | 17/17/17 |
| chebyshev | sts | 64 | 1024 | 39/39/39 | 17/17/17 |
| chebyshev | sts | 96 | 256 | 22/22/22 | 22/22/22 |
| chebyshev | sts | 96 | 512 | 27/27/27 | 22/22/22 |
| chebyshev | sts | 96 | 1024 | 39/39/39 | 22/22/22 |
| chebyshev | sts | 128 | 512 | 30/30/30 | 27/27/27 |
| chebyshev | sts | 128 | 1024 | 41/41/41 | 27/27/27 |
| chebyshev | sts | 160 | 512 | 33/33/33 | 32/32/32 |
| chebyshev | sts | 160 | 1024 | 44/44/44 | 32/32/32 |
| chebyshev | sts | 192 | 512 | 36/36/36 | 35/35/35 |
| chebyshev | sts | 192 | 1024 | 47/47/47 | 35/35/35 |
| wilkinson | sts | 32 | 512 | 145/145/145 | 16/16/16 |
| wilkinson | sts | 32 | 1024 | 298/298/298 | 17/17/17 |
| wilkinson | sts | 64 | 1024 | 279/281/279 | 27/27/27 |
| wilkinson | sts | 96 | 1024 | 263/263/263 | 41/41/41 |
