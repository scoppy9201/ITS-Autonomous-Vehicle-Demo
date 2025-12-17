import cv2
import numpy as np
import time

prev_left_fit = None
prev_right_fit = None
prev_time = time.time()
# Buffer để xử lý vạch đứt
left_buffer = []
right_buffer = []
BUFFER_SIZE = 5

def region_of_interest_dynamic(img):
    """ROI động - CHỈ tập trung vào làn xe đang đi"""
    h, w = img.shape[:2]
    
    # ROI hẹp hơn - chỉ làn giữa, không quét ra 2 bên
    polygon = np.array([[
        (int(w * 0.30), h),
        (int(w * 0.42), int(h * 0.65)),
        (int(w * 0.58), int(h * 0.65)),
        (int(w * 0.70), h)
    ]])
    
    mask = np.zeros_like(img)
    cv2.fillPoly(mask, polygon, 255)
    return cv2.bitwise_and(img, mask)

def color_filter_advanced(frame):
    """Color filter cải tiến - TỐT HƠN cho vạch đứt"""
    # HSV cho màu vàng - NỚI RỘNG
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (15, 60, 60), (35, 255, 255))
    
    # HLS cho màu trắng - GIẢM threshold
    hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
    white = cv2.inRange(hls, (0, 180, 0), (255, 255, 255))
    
    # LAB cho edge detection
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_channel = lab[:, :, 0]
    l_thresh = cv2.inRange(l_channel, 200, 255)
    
    # Combine
    combined = cv2.bitwise_or(yellow, white)
    combined = cv2.bitwise_or(combined, l_thresh)
    
    return combined

def get_perspective_transform(img):
    """Perspective transform - BÁM SÁT MẶT ĐƯỜNG"""
    h, w = img.shape[:2]
    
    # Source points - ĐIỀU CHỈNH để sát đường hơn
    src = np.float32([
        [w * 0.42, h * 0.70],  # Top left - cao hơn một chút
        [w * 0.58, h * 0.70],  # Top right
        [w * 0.20, h * 0.98],  # Bottom left - SÁT đáy
        [w * 0.80, h * 0.98]   # Bottom right - SÁT đáy
    ])
    
    dst = np.float32([
        [w * 0.35, 0],
        [w * 0.65, 0],
        [w * 0.35, h],
        [w * 0.65, h]
    ])
    
    M = cv2.getPerspectiveTransform(src, dst)
    M_inv = cv2.getPerspectiveTransform(dst, src)
    
    return M, M_inv

def find_lane_pixels_targeted(binary_warped):
    """Sliding window - NÂNG CAO cho vạch đứt"""
    h, w = binary_warped.shape
    
    # Histogram CHỈ ở phần dưới
    histogram = np.sum(binary_warped[int(h * 0.5):, :], axis=0)
    
    # Smooth histogram để ổn định
    kernel = np.ones(15) / 15
    histogram = np.convolve(histogram, kernel, mode='same')
    
    # Tìm peak - CHỈ trong vùng giữa (30%-70%)
    left_region = histogram[int(w*0.3):int(w*0.5)]
    right_region = histogram[int(w*0.5):int(w*0.7)]
    
    if len(left_region) > 0 and len(right_region) > 0:
        leftx_base = np.argmax(left_region) + int(w*0.3)
        rightx_base = np.argmax(right_region) + int(w*0.5)
    else:
        leftx_base = int(w * 0.4)
        rightx_base = int(w * 0.6)
    
    # Sliding window parameters - ĐIỀU CHỈNH cho vạch đứt
    nwindows = 10
    margin = 80  # TĂNG margin
    minpix = 25  # GIẢM threshold
    
    window_height = h // nwindows
    
    nonzero = binary_warped.nonzero()
    nonzeroy = np.array(nonzero[0])
    nonzerox = np.array(nonzero[1])
    
    leftx_current = leftx_base
    rightx_current = rightx_base
    
    left_lane_inds = []
    right_lane_inds = []
    
    for window in range(nwindows):
        win_y_low = h - (window + 1) * window_height
        win_y_high = h - window * window_height
        
        win_xleft_low = leftx_current - margin
        win_xleft_high = leftx_current + margin
        win_xright_low = rightx_current - margin
        win_xright_high = rightx_current + margin
        
        good_left_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) & 
                         (nonzerox >= win_xleft_low) & (nonzerox < win_xleft_high)).nonzero()[0]
        good_right_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) & 
                          (nonzerox >= win_xright_low) & (nonzerox < win_xright_high)).nonzero()[0]
        
        left_lane_inds.append(good_left_inds)
        right_lane_inds.append(good_right_inds)
        
        # Recenter - CHO PHÉP nhảy xa hơn cho vạch đứt
        if len(good_left_inds) > minpix:
            new_leftx = int(np.mean(nonzerox[good_left_inds]))
            if abs(new_leftx - leftx_current) < 90:
                leftx_current = new_leftx
                
        if len(good_right_inds) > minpix:
            new_rightx = int(np.mean(nonzerox[good_right_inds]))
            if abs(new_rightx - rightx_current) < 90:
                rightx_current = new_rightx
    
    try:
        left_lane_inds = np.concatenate(left_lane_inds)
        right_lane_inds = np.concatenate(right_lane_inds)
    except ValueError:
        return np.array([]), np.array([]), np.array([]), np.array([])
    
    leftx = nonzerox[left_lane_inds]
    lefty = nonzeroy[left_lane_inds]
    rightx = nonzerox[right_lane_inds]
    righty = nonzeroy[right_lane_inds]
    
    return leftx, lefty, rightx, righty

def fit_poly_smooth(img_shape, leftx, lefty, rightx, righty):
    """Fit polynomial với BUFFER - xử lý vạch đứt"""
    global left_buffer, right_buffer
    
    # GIẢM threshold cho vạch đứt
    if len(lefty) < 15 or len(righty) < 15:
        # Không đủ điểm - dùng buffer
        if len(left_buffer) > 0 and len(right_buffer) > 0:
            left_fit = np.mean(left_buffer, axis=0)
            right_fit = np.mean(right_buffer, axis=0)
        else:
            return None
    else:
        # Đủ điểm - fit bình thường
        try:
            left_fit = np.polyfit(lefty, leftx, 2)
            right_fit = np.polyfit(righty, rightx, 2)
            
            # Thêm vào buffer
            left_buffer.append(left_fit)
            right_buffer.append(right_fit)
            
            # Giới hạn buffer
            if len(left_buffer) > BUFFER_SIZE:
                left_buffer.pop(0)
            if len(right_buffer) > BUFFER_SIZE:
                right_buffer.pop(0)
        except:
            if len(left_buffer) > 0 and len(right_buffer) > 0:
                left_fit = np.mean(left_buffer, axis=0)
                right_fit = np.mean(right_buffer, axis=0)
            else:
                return None
    
    # Generate y values
    ploty = np.linspace(0, img_shape[0] - 1, img_shape[0])
    
    # Calculate x values
    left_fitx = left_fit[0] * ploty**2 + left_fit[1] * ploty + left_fit[2]
    right_fitx = right_fit[0] * ploty**2 + right_fit[1] * ploty + right_fit[2]
    
    return left_fit, right_fit, left_fitx, right_fitx, ploty

def draw_lane_smooth(undist, warped, left_fitx, right_fitx, ploty, Minv):
    """Vẽ làn đường - CHỈ VẼ PHẦN GẦN"""
    warp_zero = np.zeros_like(warped).astype(np.uint8)
    color_warp = np.dstack((warp_zero, warp_zero, warp_zero))
    
    # CHỈ vẽ 50% dưới - phần gần xe
    h = warped.shape[0]
    start_idx = int(h * 0.5)
    
    ploty_bottom = ploty[start_idx:]
    left_fitx_bottom = left_fitx[start_idx:]
    right_fitx_bottom = right_fitx[start_idx:]
    
    # Tạo điểm cho polygon
    pts_left = np.array([np.transpose(np.vstack([left_fitx_bottom, ploty_bottom]))])
    pts_right = np.array([np.flipud(np.transpose(np.vstack([right_fitx_bottom, ploty_bottom])))])
    pts = np.hstack((pts_left, pts_right))
    
    # Vẽ vùng xanh
    cv2.fillPoly(color_warp, np.int_([pts]), (0, 255, 0))
    
    # Vẽ đường viền
    cv2.polylines(color_warp, np.int32([pts_left]), isClosed=False, 
                  color=(255, 200, 0), thickness=18)
    cv2.polylines(color_warp, np.int32([pts_right]), isClosed=False, 
                  color=(255, 200, 0), thickness=18)
    
    # Warp back
    newwarp = cv2.warpPerspective(color_warp, Minv, 
                                   (undist.shape[1], undist.shape[0]))
    
    result = cv2.addWeighted(undist, 1, newwarp, 0.35, 0)
    
    return result

def calculate_curve_radius(left_fitx, right_fitx, ploty):
    """Tính bán kính đường cong"""
    y_eval = np.max(ploty)
    
    ym_per_pix = 30 / 720
    xm_per_pix = 3.7 / 700
    
    left_fit_cr = np.polyfit(ploty * ym_per_pix, left_fitx * xm_per_pix, 2)
    right_fit_cr = np.polyfit(ploty * ym_per_pix, right_fitx * xm_per_pix, 2)
    
    left_curverad = ((1 + (2 * left_fit_cr[0] * y_eval * ym_per_pix + left_fit_cr[1])**2)**1.5) / np.absolute(2 * left_fit_cr[0])
    right_curverad = ((1 + (2 * right_fit_cr[0] * y_eval * ym_per_pix + right_fit_cr[1])**2)**1.5) / np.absolute(2 * right_fit_cr[0])
    
    return (left_curverad + right_curverad) / 2

def add_metrics(img, curvature, offset):
    """Thêm metrics"""
    global prev_time
    
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    cv2.putText(img, f"Radius: {curvature:.1f} m", 
                (30, 50), font, 0.9, (255, 255, 255), 2)
    
    direction = "right" if offset > 0 else "left"
    cv2.putText(img, f"Offset: {abs(offset):.2f}m to {direction}", 
                (30, 90), font, 0.9, (255, 255, 255), 2)
    
    if abs(offset) > 0.5:
        status = "ADJUST STEERING!"
        color = (0, 0, 255)
    else:
        status = "CENTERED"
        color = (0, 255, 0)
    
    cv2.putText(img, status, (30, 130), font, 0.9, color, 2)
    
    now = time.time()
    fps = 1 / (now - prev_time + 1e-6)
    prev_time = now
    cv2.putText(img, f"FPS: {int(fps)}", (30, 170), font, 0.9, (0, 255, 0), 2)
    
    # Vẽ tâm xe
    car_center = w // 2
    cv2.line(img, (car_center, h), (car_center, int(h*0.7)), (255, 0, 255), 3)
    cv2.circle(img, (car_center, h - 30), 10, (255, 0, 255), -1)
    
    return img

def process_lane(img):
    """Pipeline chính - ỔN ĐỊNH & XỬ LÝ VẠCH ĐỨT"""
    global prev_left_fit, prev_right_fit
    
    h, w = img.shape[:2]
    
    # 1. Color filtering - CẢI TIẾN
    color_binary = color_filter_advanced(img)
    
    # 2. ROI động
    roi_binary = region_of_interest_dynamic(color_binary)
    
    # 3. Morphology MẠNH HƠN - nối vạch đứt
    # Closing để nối các đoạn đứt
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 15))
    roi_binary = cv2.morphologyEx(roi_binary, cv2.MORPH_CLOSE, kernel_close)
    
    # Opening để bỏ nhiễu
    kernel_open = np.ones((3, 3), np.uint8)
    roi_binary = cv2.morphologyEx(roi_binary, cv2.MORPH_OPEN, kernel_open)
    
    # 4. Perspective transform
    M, M_inv = get_perspective_transform(img)
    warped = cv2.warpPerspective(roi_binary, M, (w, h), flags=cv2.INTER_LINEAR)
    
    # 5. Gaussian blur
    warped = cv2.GaussianBlur(warped, (5, 5), 0)
    
    # 6. Find lane pixels
    leftx, lefty, rightx, righty = find_lane_pixels_targeted(warped)
    
    # 7. Fit polynomial với BUFFER
    result = fit_poly_smooth(warped.shape, leftx, lefty, rightx, righty)
    
    if result is None:
        # Use previous
        if prev_left_fit is not None:
            ploty = np.linspace(0, h - 1, h)
            left_fitx = prev_left_fit[0] * ploty**2 + prev_left_fit[1] * ploty + prev_left_fit[2]
            right_fitx = prev_right_fit[0] * ploty**2 + prev_right_fit[1] * ploty + prev_right_fit[2]
            curvature = 1000
            offset = 0
        else:
            return img
    else:
        left_fit, right_fit, left_fitx, right_fitx, ploty = result
        
        # Smooth MẠNH với frame trước
        alpha = 0.25  # 75% frame cũ + 25% frame mới
        if prev_left_fit is not None:
            left_fit = (1 - alpha) * prev_left_fit + alpha * left_fit
            right_fit = (1 - alpha) * prev_right_fit + alpha * right_fit
        
        prev_left_fit = left_fit
        prev_right_fit = right_fit
        
        # Recalculate
        left_fitx = left_fit[0] * ploty**2 + left_fit[1] * ploty + left_fit[2]
        right_fitx = right_fit[0] * ploty**2 + right_fit[1] * ploty + right_fit[2]
        
        curvature = calculate_curve_radius(left_fitx, right_fitx, ploty)
        
        xm_per_pix = 3.7 / 700
        car_center = w / 2
        lane_center = (left_fitx[-1] + right_fitx[-1]) / 2
        offset = (car_center - lane_center) * xm_per_pix
    
    # 8. Draw lane
    output = draw_lane_smooth(img, warped, left_fitx, right_fitx, ploty, M_inv)
    
    # 9. Add metrics
    output = add_metrics(output, curvature, offset)
    
    return output