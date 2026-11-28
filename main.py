from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


THU_MUC_GOC = Path(__file__).resolve().parent
THU_MUC_ANH = THU_MUC_GOC / "image-data"
THU_MUC_KET_QUA = THU_MUC_GOC / "results"
DINH_DANG_ANH = {".jpg", ".jpeg", ".png", ".bmp"}


def quet_danh_sach_anh():
    """Quet truc tiep cac anh dang co trong thu muc dau vao."""
    if not THU_MUC_ANH.is_dir():
        print(f"Loi: Khong tim thay thu muc '{THU_MUC_ANH}'.")
        return []

    try:
        danh_sach_anh = [
            tep
            for tep in THU_MUC_ANH.iterdir()
            if tep.is_file() and tep.suffix.lower() in DINH_DANG_ANH
        ]
    except OSError as loi:
        print(f"Loi khi doc thu muc anh: {loi}")
        return []

    return sorted(danh_sach_anh, key=lambda tep: tep.name.lower())


def chon_anh():
    """Hien thi menu va quet lai thu muc moi lan menu duoc mo."""
    while True:
        danh_sach_anh = quet_danh_sach_anh()

        print("\n========================================")
        print("\nDANH SACH ANH:")

        if danh_sach_anh:
            for so_thu_tu, tep_anh in enumerate(danh_sach_anh, start=1):
                print(f"{so_thu_tu}. {tep_anh.name}")
        else:
            print("Khong co anh trong thu muc image-data.")

        print("\n0. Thoat chuong trinh")
        if not danh_sach_anh:
            lua_chon = input("Nhan Enter de quet lai, hoac nhap 0 de thoat: ").strip()
            if lua_chon == "0":
                return None
            continue

        lua_chon = input("\nNhap lua chon: ").strip()
        try:
            so_thu_tu = int(lua_chon)
        except ValueError:
            print("Lua chon khong hop le. Vui long nhap mot so.")
            continue

        if so_thu_tu == 0:
            return None

        if 1 <= so_thu_tu <= len(danh_sach_anh):
            tep_anh = danh_sach_anh[so_thu_tu - 1]
            if not tep_anh.is_file():
                print("Anh vua chon khong con ton tai. Vui long chon lai.")
                continue
            return tep_anh

        print("So thu tu khong ton tai trong danh sach.")


def hien_menu_thuat_toan():
    print("\n========================================")
    print("           CAC THUAT TOAN")
    print("========================================")
    print("1. Chuyen anh xam (Grayscale)")
    print("2. Can bang histogram (Histogram Equalization)")
    print("3. Loc Gaussian (Gaussian Filter)")
    print("4. Loc trung vi (Median Filter)")
    print("5. Lam sac net anh (Image Sharpening)")
    print("6. Dieu chinh do sang (Gamma Correction)")
    print("\n8. Chon anh khac")
    print("0. Thoat chuong trinh")
    return input("\nNhap lua chon: ").strip()


def luu_ket_qua(anh, duong_dan):
    """Tao thu muc can thiet va ghi anh ket qua."""
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(duong_dan), anh):
        raise OSError(f"Khong the ghi anh ket qua: {duong_dan}")


def xu_ly_grayscale(anh, tep_anh):
    anh_xam = cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY)
    duong_dan = (
        THU_MUC_KET_QUA
        / "grayscale"
        / f"{tep_anh.name}_grayscale.png"
    )
    luu_ket_qua(anh_xam, duong_dan)
    return duong_dan


def xu_ly_histogram(anh, tep_anh):
    anh_xam = cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY)

    # Can bang histogram dan deu cac muc sang, giup tang do tuong phan anh xam.
    anh_can_bang = cv2.equalizeHist(anh_xam)
    histogram_truoc = cv2.calcHist([anh_xam], [0], None, [256], [0, 256])
    histogram_sau = cv2.calcHist([anh_can_bang], [0], None, [256], [0, 256])

    thu_muc = THU_MUC_KET_QUA / "histogram"
    duong_dan_anh = thu_muc / f"{tep_anh.name}_equalized.png"
    duong_dan_bieu_do = thu_muc / f"{tep_anh.name}_histogram.png"
    luu_ket_qua(anh_can_bang, duong_dan_anh)

    thu_muc.mkdir(parents=True, exist_ok=True)
    hinh, truc = plt.subplots(1, 2, figsize=(12, 4))
    try:
        truc[0].plot(histogram_truoc, color="gray")
        truc[0].set_title("Histogram truoc khi can bang")
        truc[0].set_xlim([0, 256])
        truc[1].plot(histogram_sau, color="blue")
        truc[1].set_title("Histogram sau khi can bang")
        truc[1].set_xlim([0, 256])
        hinh.tight_layout()
        hinh.savefig(duong_dan_bieu_do)
    finally:
        plt.close(hinh)

    return duong_dan_anh, duong_dan_bieu_do


def xu_ly_gaussian_filter(anh, tep_anh):
    anh_lam_muot = cv2.GaussianBlur(anh, (5, 5), 1.0)
    duong_dan = (
        THU_MUC_KET_QUA
        / "gaussian"
        / f"{tep_anh.name}_gaussian.png"
    )
    luu_ket_qua(anh_lam_muot, duong_dan)
    return duong_dan


def xu_ly_median_filter(anh, tep_anh):
    anh_loc = cv2.medianBlur(anh, 5)
    duong_dan = (
        THU_MUC_KET_QUA
        / "median"
        / f"{tep_anh.name}_median.png"
    )
    luu_ket_qua(anh_loc, duong_dan)
    return duong_dan


# def xu_ly_sharpening(anh, tep_anh):
#     kernel = np.array(
#         [
#             [0, -1, 0],
#             [-1, 5, -1],
#             [0, -1, 0],
#         ]
#     )
#     anh_sac_net = cv2.filter2D(anh, -1, kernel)
#     duong_dan = (
#         THU_MUC_KET_QUA
#         / "sharpen"
#         / f"{tep_anh.name}_sharpen.png"
#     )
#     luu_ket_qua(anh_sac_net, duong_dan)
#     return duong_dan


def xu_ly_sharpening(anh, tep_anh):
    # Lam mo anh de tach thanh phan chi tiet
    anh_lam_mo = cv2.GaussianBlur(anh, (0, 0), 3)

    # Tang do sac net voi cuong do 90%
    alpha = 1.9
    beta = 1 - alpha

    anh_sac_net = cv2.addWeighted(
        anh,
        alpha,
        anh_lam_mo,
        beta,
        0
    )

    duong_dan = (
        THU_MUC_KET_QUA
        / "sharpen"
        / f"{tep_anh.name}_sharpen.png"
    )

    luu_ket_qua(anh_sac_net, duong_dan)
    return duong_dan



def nhap_gamma():
    gia_tri = input("Nhap he so gamma (> 0): ").strip()
    try:
        gamma = float(gia_tri)
    except ValueError:
        print("Gamma khong hop le. Vui long nhap mot so.")
        return None

    if not np.isfinite(gamma) or gamma <= 0:
        print("Gamma phai la mot so huu han lon hon 0.")
        return None
    return gamma


def xu_ly_gamma(anh, tep_anh, gamma):
    muc_sang = np.arange(256, dtype=np.float32) / 255.0
    bang_tra_cuu = np.clip(
        255.0 * np.power(muc_sang, 1.0 / gamma), 0, 255
    ).astype(np.uint8)
    anh_dieu_chinh = cv2.LUT(anh, bang_tra_cuu)

    gamma_ten = f"{gamma:g}".replace(".", "_")
    duong_dan = (
        THU_MUC_KET_QUA
        / "gamma"
        / f"{tep_anh.name}_gamma_{gamma_ten}.png"
    )
    luu_ket_qua(anh_dieu_chinh, duong_dan)
    return duong_dan


def main():
    while True:
        tep_anh = chon_anh()
        if tep_anh is None:
            print("Da thoat chuong trinh.")
            return

        if not tep_anh.is_file():
            print("Anh vua chon khong con ton tai. Vui long chon lai.")
            continue

        anh = cv2.imread(str(tep_anh), cv2.IMREAD_COLOR)
        if anh is None:
            print(f"Loi: Khong the doc anh '{tep_anh.name}'. Vui long chon anh khac.")
            continue

        chieu_cao, chieu_rong = anh.shape[:2]
        print(f"\nAnh da chon: {tep_anh.name}")
        print(f"Kich thuoc: {chieu_rong} x {chieu_cao} pixel")

        while True:
            lua_chon = hien_menu_thuat_toan()
            try:
                so_chuc_nang = int(lua_chon)
            except ValueError:
                print("Lua chon khong hop le. Vui long nhap mot so.")
                continue

            if so_chuc_nang == 0:
                print("Da thoat chuong trinh.")
                return
            if so_chuc_nang == 8:
                break
            if so_chuc_nang not in range(1, 7):
                print("Chuc nang khong ton tai. Vui long chon lai.")
                continue

            try:
                if so_chuc_nang == 1:
                    duong_dan = xu_ly_grayscale(anh, tep_anh)
                    print(f"Xu ly thanh cong. Da luu anh tai: {duong_dan}")
                elif so_chuc_nang == 2:
                    duong_dan_anh, duong_dan_bieu_do = xu_ly_histogram(
                        anh, tep_anh
                    )
                    print(f"Xu ly thanh cong. Da luu anh tai: {duong_dan_anh}")
                    print(f"Da luu bieu do tai: {duong_dan_bieu_do}")
                elif so_chuc_nang == 3:
                    duong_dan = xu_ly_gaussian_filter(anh, tep_anh)
                    print(f"Xu ly thanh cong. Da luu anh tai: {duong_dan}")
                elif so_chuc_nang == 4:
                    duong_dan = xu_ly_median_filter(anh, tep_anh)
                    print(f"Xu ly thanh cong. Da luu anh tai: {duong_dan}")
                elif so_chuc_nang == 5:
                    duong_dan = xu_ly_sharpening(anh, tep_anh)
                    print(f"Xu ly thanh cong. Da luu anh tai: {duong_dan}")
                else:
                    gamma = nhap_gamma()
                    if gamma is None:
                        continue
                    duong_dan = xu_ly_gamma(anh, tep_anh, gamma)
                    print(f"Xu ly thanh cong. Da luu anh tai: {duong_dan}")
            except (OSError, cv2.error, ValueError) as loi:
                print(f"Loi khi xu ly anh: {loi}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nDa dung chuong trinh theo yeu cau.")
