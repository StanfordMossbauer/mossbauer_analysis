"""Diverging brick / teal colour map, white at the centre, 256 colours.

Sampled from the colour bar of the reference figure Lorenzo supplied on 2026-12-04 (a Poisson goodness-of-fit map
on a +/-3 sigma scale), 17 pixel columns averaged per row and resampled to 256 steps, so it is that figure's ramp,
not a named colour map: the closest named ones are all far off (RdBu_r 0.057, cmocean balance 0.113 mean |dRGB|).

Against cmocean 'balance': the positive arm is the same family of bricks but lighter at the same fraction
(BRICKTEAL(0.75) #ef875c vs BALANCE(0.75) #bf573a; BALANCE's brick sits at BRICKTEAL(0.84) #b1583c), and the
negative arm is teal instead of blue (BRICKTEAL(0.25) #5dcbcf vs BALANCE(0.25) #3888ba). Ends: #2b3047 and
#460a05, white at the centre. BRICK = BRICKTEAL(0.84) #b1583c is the fit curve of PRL Fig. 3(b), matching the brick that BALANCE(0.75) gave.
TEAL = BRICKTEAL(0.12) #3b7b89 is its partner: not the mirror fraction but the one of equal lightness, L* 48.1
against the brick's 47.8 (the mirror, BRICKTEAL(0.16) #42909d, is L* 55.6, so it would read lighter than the
brick). The two label the fw / bw velocity bands of Figs. 1(c) and 2(a); the bands themselves are BAND_BRICK
#f09670 and BAND_TEAL #55bbc1 at BAND_ALPHA, a lightness-matched pair (L* 70.5 and 70.4) in the brighter half of
the map, where both arms are most chromatic (the brick peaks at 0.76, the teal at 0.26).
"""
from matplotlib.colors import ListedColormap
_HEX = (
    '2b30472c32492b354b2b374d2c39502c3b522c3e542c3f552c43582c455b2d485d2d4a5e2d4d612e4e632f52652f5467'
    '30576a30596c305c6e315e70326172336374336577346778346879356c7c366e7e3771813772823976853977863b7b89'
    '3b7d8a3d808e3d818f3e85923f8693408a96408b97428f9b42909d45949f4595a04698a3479aa4499ea7499fa94aa2ac'
    '4ba3ad4ca7b04da8b14facb450adb651b0b852b2ba53b6bd54b7be55bbc156bcc358c0c559c2c75ac5c95bc7cb5ccace'
    '5dcbcf5fcdd05fcdd160cdd160ced261cfd363d0d464d1d465d1d566d2d668d3d66ad4d76bd4d86cd5d96ed6d971d7da'
    '72d7db74d8db76d9dc79dade7bdbde7ddbde7fdcdf82dde084dee087dee189dfe28de0e38fe1e391e1e494e2e598e3e6'
    '9ae4e79de5e89fe6e9a3e7e9a6e8eaa9e9ebabe9ecafeaecb2ebedb5eceeb8eceebbeeefbeeef0c1eff1c5f0f1c8f1f2'
    'cbf2f3cef3f4d2f4f4d5f4f5d8f5f6dcf6f7dff7f8e2f7f9e5f8fae9f9faecfafbf0fcfcf3fcfcf7fdfdfafefefdffff'
    'fffefefffcfcfefaf8fef8f6fdf6f3fdf4f1fdf3eefcf0ecfcefe9fcede7fbebe3fbe9e1fbe7defbe5dcfae3d9fae1d6'
    'fadfd4f9ddd2f9dbcef9daccf8d8c9f8d6c6f8d4c4f8d2c2f7d1c1f7cebdf7cebcf6cab7f6cab7f6c6b2f6c6b1f5c2ad'
    'f5c2adf5bfa8f5bfa7f4bba3f4bba2f4b79df4b79df3b399f3b298f3b093f3b092f2ac8ef2ac8ef2a889f2a887f2a585'
    'f2a484f1a280f1a17ef19e7af19d7af19a75f09974f09771f09670f0936cf0926aef8f67ef8e66ef8b61ef8a61ef885d'
    'ef875cec8459ea8359e68057e47f56e17c55df7b54dc7852da7751d6744ed4734ed0704ccf6f4bcb6c4aca6b49c66846'
    'c46746c06443bf6343bb6041b95f40b65d3fb45a3eb1583caf573bab543aa95238a55037a34f35a14c349f4a339c4831'
    '99463096442f93422e90402c8e3e2a8b3c29893b288538268337257f34247e33237c3121792f20762d1f732b1d70291c'
    '6d271a6c2519692318662116631f15601d145d1b135c1a1159181056160f53140e50120c4d100a4c0f09490c08460a05'
)
BRICKTEAL = ListedColormap(['#' + _HEX[i:i + 6] for i in range(0, len(_HEX), 6)], name='brickteal')
BRICK, TEAL = BRICKTEAL(0.84), BRICKTEAL(0.12)
# fw / bw exposure windows of PRL Figs. 1(c) and 2(a): the band in the colours the Fig. 3 map is actually made of
# (its bins at +/-1 sigma of the per-bin noise sit near 0.675 / 0.325), the label in the darker BRICK / TEAL so 5 pt
# text still reads on white.
BAND_BRICK, BAND_TEAL, BAND_ALPHA = BRICKTEAL(0.72), BRICKTEAL(0.223), 0.38
