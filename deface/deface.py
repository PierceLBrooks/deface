#!/usr/bin/env python3

import logging
import traceback
import argparse
import json
import mimetypes
import os
import sys
import copy
from typing import Dict, Tuple, List

import tqdm
import skimage.draw
import numpy as np
import imageio
import imageio.v2 as iio
import imageio.plugins.ffmpeg
import cv2

from deface import __version__
from deface.centerface import CenterFace

from deepface import DeepFace


def overlap_bb(left, right):
    """
    if left[0] > left[2]:
        return 0.0
    if left[1] > left[3]:
        return 0.0
    if right[0] > right[2]:
        return 0.0
    if right[1] > right[3]:
        return 0.0
    """

    x_left = max(left[0], right[0])
    y_top = max(left[1], right[1])
    x_right = min(left[2], right[2])
    y_bottom = min(left[3], right[3])

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    intersection_area = ((x_right - x_left) + 1) * ((y_bottom - y_top) + 1)

    left_area = ((left[2] - left[0]) + 1) * ((left[3] - left[1]) + 1)
    right_area = ((right[2] - right[0]) + 1) * ((right[3] - right[1]) + 1)

    area = intersection_area / float((left_area + right_area) - intersection_area)
    return min(max(area, 0.0), 1.0)


def contain_bb(x1, y1, x2, y2, x, y):
    if sys.flags.debug:
        print(str(tuple([x1, y1, x2, y2, x, y])))
    if x >= x1 and x <= x2 and y >= y1 and y <= y2:
        return True
    return False


def intersect_bb(left, right):
    if contain_bb(left[0], left[1], left[2], left[3], right[0], right[1]):
        return True
    if contain_bb(left[0], left[1], left[2], left[3], right[0], right[3]):
        return True
    if contain_bb(left[0], left[1], left[2], left[3], right[1], right[1]):
        return True
    if contain_bb(left[0], left[1], left[2], left[3], right[1], right[3]):
        return True
    return False


def scale_bb(x1, y1, x2, y2, mask_scale=1.0):
    s = mask_scale - 1.0
    h, w = y2 - y1, x2 - x1
    y1 -= h * s
    y2 += h * s
    x1 -= w * s
    x2 += w * s
    return np.round([x1, y1, x2, y2]).astype(int)


def verify_face(left, right):
    try:
        verification = DeepFace.verify(img1_path=os.path.basename(left), img2_path=os.path.basename(right))
        if verification["verified"]:
            return verification["distance"]
        return 1.0
    except KeyboardInterrupt as err:
        return None
    except:
        pass
    return 1.0


def draw_det(
        frame_idx, frame, oframe, score, det_idx, x1, y1, x2, y2, ox1, oy1, ox2, oy2,
        replacewith: str = 'blur',
        ellipse: bool = True,
        draw_scores: bool = False,
        ovcolor: Tuple[int] = (0, 0, 0),
        exemptions: List[str] = [],
        replaceimg = None,
        mosaicsize: int = 20,
        past = [],
        skip: bool = False,
        drifts: int = 0
):
    if drifts > 0:
        intersections = 0.0
        left = (ox1, oy1, ox2, oy2)
        for i in range(min(len(past), drifts)):
            if len(past[i]) == 0:
                continue
            for j in range(len(past[i])):
                right = tuple(past[i][j][:4])
                #if intersect_bb(left, right) or intersect_bb(right, left):
                intersection = overlap_bb(left, right)
                if past[i][j][len(past[i][j]) - 1]:
                    intersection *= -1.0
                intersections += intersection
        if intersections > float(min(len(past), drifts)) * 0.5:
            return False
    if len(exemptions) > 0 and abs(x2 - x1) > 100 and abs(y2 - y1) > 100 and not skip:
        #"""
        ex1, ey1, ex2, ey2 = scale_bb(ox1, oy1, ox2, oy2, 2.0)
        ey1, ey2 = max(0, ey1), min(frame.shape[0] - 1, ey2)
        ex1, ex2 = max(0, ex1), min(frame.shape[1] - 1, ex2)
        eframe = frame[ey1:ey2, ex1:ex2]
        #"""
        #eframe = frame[oy1:oy2, ox1:ox2]
        path = os.path.join(os.getcwd(), os.path.basename(sys.argv[0])+".png")
        imageio.imsave(path, eframe)
        verification = True
        for i in range(len(exemptions)):
            exemption = exemptions[i]
            try:
                verification = DeepFace.verify(img1_path=os.path.basename(path), img2_path=os.path.basename(exemption))
                try:
                    try:
                        if verification["verified"] and verification["distance"] > 0.2 and i+1 < len(exemptions):
                            face = os.path.join(os.getcwd(), os.path.basename(sys.argv[0])+"."+str(len(exemptions))+".png")
                            for j in range(i+1, len(exemptions)):
                                facial = verify_face(exemptions[j], path)
                                if facial == None:
                                    if sys.flags.debug:
                                        print("KeyboardInterrupt")
                                    return None
                                if facial < 0.2:
                                    face = None
                                    break
                            if face is not None:
                                if not os.path.exists(face):
                                    imageio.imsave(face, eframe)
                    except KeyError as err:
                        pass
                    verification = not verification["verified"]
                except KeyError as keyerr:
                    verification = True
                    if sys.flags.debug:
                        logging.error(traceback.format_exc())
            except ValueError as valerr:
                verification = True
                if sys.flags.debug:
                    logging.error(traceback.format_exc())
                if "img1_path" in str(traceback.format_exc()):
                    break
            except KeyboardInterrupt as err:
                if sys.flags.debug:
                    print("KeyboardInterrupt")
                return None
            if not verification:
                if sys.flags.debug:
                    print(exemption+" @ "+str(det_idx))
                break
        if not sys.flags.debug:
            os.remove(path)
        if not verification:
            return False
    if replacewith == 'solid':
        cv2.rectangle(oframe, (x1, y1), (x2, y2), ovcolor, -1)
    elif replacewith == 'blur':
        bf = 2  # blur factor (number of pixels in each dimension that the face will be reduced to)
        blurred_box =  cv2.blur(
            frame[y1:y2, x1:x2],
            (abs(x2 - x1) // bf, abs(y2 - y1) // bf)
        )
        if ellipse:
            roibox = frame[y1:y2, x1:x2]
            # Get y and x coordinate lists of the "bounding ellipse"
            ey, ex = skimage.draw.ellipse((y2 - y1) // 2, (x2 - x1) // 2, (y2 - y1) // 2, (x2 - x1) // 2)
            roibox[ey, ex] = blurred_box[ey, ex]
            oframe[y1:y2, x1:x2] = roibox
        else:
            oframe[y1:y2, x1:x2] = blurred_box
    elif replacewith == 'img':
        target_size = (x2 - x1, y2 - y1)
        resized_replaceimg = cv2.resize(replaceimg, target_size)
        if replaceimg.shape[2] == 3:  # RGB
            oframe[y1:y2, x1:x2] = resized_replaceimg
        elif replaceimg.shape[2] == 4:  # RGBA
            oframe[y1:y2, x1:x2] = frame[y1:y2, x1:x2] * (1 - resized_replaceimg[:, :, 3:] / 255) + resized_replaceimg[:, :, :3] * (resized_replaceimg[:, :, 3:] / 255)
    elif replacewith == 'mosaic':
        for y in range(y1, y2, mosaicsize):
            for x in range(x1, x2, mosaicsize):
                pt1 = (x, y)
                pt2 = (min(x2, x + mosaicsize - 1), min(y2, y + mosaicsize - 1))
                color = (int(frame[y, x][0]), int(frame[y, x][1]), int(frame[y, x][2]))
                cv2.rectangle(oframe, pt1, pt2, color, -1)
    elif replacewith == 'none':
        pass
    if draw_scores:
        cv2.putText(
            oframe, f'{score:.2f}', (x1 + 0, y1 - 20),
            cv2.FONT_HERSHEY_DUPLEX, 0.5, (0, 255, 0)
        )
    return True


def anonymize_frame(
        dets, past, frame_idx, frame, oframe, mask_scale,
        replacewith, ellipse, draw_scores, exemptions, replaceimg, mosaicsize, skips, drifts
):
    skip = False
    results = True
    exemption_length = len(exemptions)
    updates = []
    if len(past) > 0 and skips > 0:
        temp = frame_idx % (skips + 1)
        if temp - 1 < len(past) and not temp == 0:
            skip = True
            if len(dets) == 0:
                dets += past[(len(past) - 1) - (temp - 1)]
    for i, det in enumerate(dets):
        update = []
        draw = True
        if not skip:
            det = det[:5]
        boxes, score = det[:4], det[4]
        if skip:
            boxes = np.array(boxes)
        ox1, oy1, ox2, oy2 = boxes.astype(int)
        x1, y1, x2, y2 = scale_bb(ox1, oy1, ox2, oy2, mask_scale)
        # Clip bb coordinates to valid frame region
        y1, y2 = max(0, y1), min(frame.shape[0] - 1, y2)
        x1, x2 = max(0, x1), min(frame.shape[1] - 1, x2)
        if len(det) > 5:
            draw = det[5]
        result = True
        if draw:
            result = draw_det(
                frame_idx, frame, oframe, score, i, x1, y1, x2, y2, ox1, oy1, ox2, oy2,
                replacewith=replacewith,
                ellipse=ellipse,
                draw_scores=draw_scores,
                exemptions=exemptions,
                replaceimg=replaceimg,
                mosaicsize=mosaicsize,
                past=past,
                skip=skip,
                drifts=drifts
            )
            if result is None:
                return None, None
        else:
            result = False
        if not result:
            if sys.flags.debug:
                print(str(i))
            results = False
        if skips > 0 or drifts > 0:
            update.append(ox1)
            update.append(oy1)
            update.append(ox2)
            update.append(oy2)
            update.append(score)
            update.append(result)
            updates.append(update)
    if not results:
        while True:
            path = os.path.join(os.getcwd(), os.path.basename(sys.argv[0])+"."+str(exemption_length)+".png")
            if not os.path.exists(path):
                break
            exemption_length += 1
            if path in exemptions:
                continue
            exemptions.append(path)
    return exemptions, updates


def cam_read_iter(reader):
    while True:
        yield reader.get_next_data()


def video_detect(
        ipath: str,
        opath: str,
        centerface: CenterFace,
        threshold: float,
        enable_preview: bool,
        cam: bool,
        nested: bool,
        replacewith: str,
        mask_scale: float,
        ellipse: bool,
        draw_scores: bool,
        ffmpeg_config: Dict[str, str],
        exemptions: List[str] = [],
        replaceimg = None,
        keep_audio: bool = True,
        mosaicsize: int = 20,
        disable_progress_output: bool = False,
        skips: int = 0,
        drifts: int = 0
):
    try:
        if 'fps' in ffmpeg_config:
            reader: imageio.plugins.ffmpeg.FfmpegFormat.Reader = imageio.get_reader(ipath, fps=ffmpeg_config['fps'])
        else:
            reader: imageio.plugins.ffmpeg.FfmpegFormat.Reader = imageio.get_reader(ipath)

        meta = reader.get_meta_data()
        _ = meta['size']
    except:
        if cam:
            print(f'Could not find video device {ipath}. Please set a valid input.')
        else:
            print(f'Could not open file {ipath} as a video file with imageio. Skipping file...')
        return

    if cam:
        nframes = None
        read_iter = cam_read_iter(reader)
    else:
        read_iter = reader.iter_data()
        nframes = reader.count_frames()
    if nested:
        bar = tqdm.tqdm(dynamic_ncols=True, total=nframes, position=1, leave=True, disable=disable_progress_output)
    else:
        bar = tqdm.tqdm(dynamic_ncols=True, total=nframes, disable=disable_progress_output)

    if opath is not None:
        _ffmpeg_config = ffmpeg_config.copy()
        #  If fps is not explicitly set in ffmpeg_config, use source video fps value
        _ffmpeg_config.setdefault('fps', meta['fps'])
        # Carry over audio from input path, use "copy" codec (no transcoding) by default
        if keep_audio and meta.get('audio_codec'):
            _ffmpeg_config.setdefault('audio_path', ipath)
            _ffmpeg_config.setdefault('audio_codec', 'copy')
        writer: imageio.plugins.ffmpeg.FfmpegFormat.Writer = imageio.get_writer(
            opath, format='FFMPEG', mode='I', **_ffmpeg_config
        )

    frame_idx = 0
    past = []
    for frame in read_iter:
        dets = []
        # Perform network inference, get bb dets but discard landmark predictions
        if len(past) > 0 and skips > 0:
            if frame_idx % (skips + 1) == 0:
                dets, _ = centerface(frame, threshold=threshold)
        else:
            dets, _ = centerface(frame, threshold=threshold)
        oframe = frame
        if len(exemptions) > 0:
            oframe = copy.deepcopy(oframe)

        exemptions, updates = anonymize_frame(
            dets, past, frame_idx, frame, oframe, mask_scale=mask_scale,
            replacewith=replacewith, ellipse=ellipse, draw_scores=draw_scores,
            exemptions=exemptions, replaceimg=replaceimg, mosaicsize=mosaicsize, skips=skips, drifts=drifts
        )
        if exemptions is None or updates is None:
            if sys.flags.debug:
                print("KeyboardInterrupt")
            break
        if (skips > 0 or drifts > 0) and (len(past) == 0 or frame_idx % (skips + 1) == 0):
            past.append(updates)
        if len(past) > max(skips, drifts):
            past = past[1:]
        frame_idx += 1

        if opath is not None:
            writer.append_data(oframe)

        if enable_preview:
            cv2.imshow('Preview of anonymization results (quit by pressing Q or Escape)', oframe[:, :, ::-1])  # RGB -> RGB
            if cv2.waitKey(1) & 0xFF in [ord('q'), 27]:  # 27 is the escape key code
                cv2.destroyAllWindows()
                break
        bar.update()
    reader.close()
    if opath is not None:
        writer.close()
    bar.close()


def image_detect(
        ipath: str,
        opath: str,
        centerface: CenterFace,
        threshold: float,
        replacewith: str,
        mask_scale: float,
        ellipse: bool,
        draw_scores: bool,
        enable_preview: bool,
        keep_metadata: bool,
        exemptions: List[str] = [],
        replaceimg = None,
        mosaicsize: int = 20,
):
    frame = iio.imread(ipath)

    if keep_metadata:
        # Source image EXIF metadata retrieval via imageio V3 lib
        metadata = imageio.v3.immeta(ipath)
        exif_dict = metadata.get("exif", None)

    # Perform network inference, get bb dets but discard landmark predictions
    dets, _ = centerface(frame, threshold=threshold)
    oframe = frame
    if len(exemptions) > 0:
        oframe = copy.deepcopy(oframe)

    exemptions = anonymize_frame(
        dets, [], 0, frame, oframe, mask_scale=mask_scale,
        replacewith=replacewith, ellipse=ellipse, draw_scores=draw_scores,
        exemptions=exemptions, replaceimg=replaceimg, mosaicsize=mosaicsize, skips=0, drifts=0
    )

    if enable_preview:
        cv2.imshow('Preview of anonymization results (quit by pressing Q or Escape)', frame[:, :, ::-1])  # RGB -> RGB
        if cv2.waitKey(0) & 0xFF in [ord('q'), 27]:  # 27 is the escape key code
            cv2.destroyAllWindows()

    imageio.imsave(opath, oframe)

    if keep_metadata:
        # Save image with EXIF metadata
        imageio.imsave(opath, oframe, exif=exif_dict)

    # print(f'Output saved to {opath}')


def get_file_type(path):
    if path.startswith('<video'):
        return 'cam'
    if not os.path.isfile(path):
        return 'notfound'
    mime = mimetypes.guess_type(path)[0]
    if mime is None:
        return None
    if mime.startswith('video'):
        return 'video'
    if mime.startswith('image'):
        return 'image'
    return mime


def get_anonymized_image(frame,
                         threshold: float,
                         replacewith: str,
                         mask_scale: float,
                         ellipse: bool,
                         draw_scores: bool,
                         exemptions: List[str] = [],
                         replaceimg = None
                         ):
    """
    Method for getting an anonymized image without CLI
    returns frame
    """

    centerface = CenterFace(in_shape=None, backend='auto')
    dets, _ = centerface(frame, threshold=threshold)
    oframe = frame
    if len(exemptions) > 0:
        oframe = copy.deepcopy(oframe)

    exemptions = anonymize_frame(
        dets, [], 0, frame, oframe, mask_scale=mask_scale,
        replacewith=replacewith, ellipse=ellipse, draw_scores=draw_scores,
        exemptions=exemptions, replaceimg=replaceimg, skips=0, drifts=0
    )

    return oframe


def parse_cli_args():
    parser = argparse.ArgumentParser(description='Video anonymization by face detection', add_help=False)
    parser.add_argument(
        'input', nargs='*',
        help=f'File path(s) or camera device name. It is possible to pass multiple paths by separating them by spaces or by using shell expansion (e.g. `$ deface vids/*.mp4`). Alternatively, you can pass a directory as an input, in which case all files in the directory will be used as inputs. If a camera is installed, a live webcam demo can be started by running `$ deface cam` (which is a shortcut for `$ deface -p \'<video0>\'`.')
    parser.add_argument(
        '--exemptions', '-e', default=None, metavar='O',
        help='Single image file path or directory of images with faces that must be exempted from blurring.')
    parser.add_argument(
        '--output', '-o', default=None, metavar='O',
        help='Output file name. Defaults to input path + postfix "_anonymized".')
    parser.add_argument(
        '--skips', default=0, type=int, metavar='O',
        help='Allow a video frame processing skip to accelerate output iteration.')
    parser.add_argument(
        '--drifts', default=0, type=int, metavar='O',
        help='Specify an interval of video frames that recently blurred regions must remain blurred.')
    parser.add_argument(
        '--thresh', '-t', default=0.2, type=float, metavar='T',
        help='Detection threshold (tune this to trade off between false positive and false negative rate). Default: 0.2.')
    parser.add_argument(
        '--scale', '-s', default=None, metavar='WxH',
        help='Downscale images for network inference to this size (format: WxH, example: --scale 640x360).')
    parser.add_argument(
        '--preview', '-p', default=False, action='store_true',
        help='Enable live preview GUI (can decrease performance).')
    parser.add_argument(
        '--boxes', default=False, action='store_true',
        help='Use boxes instead of ellipse masks.')
    parser.add_argument(
        '--draw-scores', default=False, action='store_true',
        help='Draw detection scores onto outputs.')
    parser.add_argument(
        '--disable-progress-output', default=False, action='store_true',
        help='Disable video progress output to console.')
    parser.add_argument(
        '--mask-scale', default=1.3, type=float, metavar='M',
        help='Scale factor for face masks, to make sure that masks cover the complete face. Default: 1.3.')
    parser.add_argument(
        '--replacewith', default='blur', choices=['blur', 'solid', 'none', 'img', 'mosaic'],
        help='Anonymization filter mode for face regions. "blur" applies a strong gaussian blurring, "solid" draws a solid black box, "none" does leaves the input unchanged, "img" replaces the face with a custom image and "mosaic" replaces the face with mosaic. Default: "blur".')
    parser.add_argument(
        '--replaceimg', default='replace_img.png',
        help='Anonymization image for face regions. Requires --replacewith img option.')
    parser.add_argument(
        '--mosaicsize', default=20, type=int, metavar='width',
        help='Setting the mosaic size. Requires --replacewith mosaic option. Default: 20.')
    parser.add_argument(
        '--keep-audio', '-k', default=True, action='store_true',
        help='Keep audio from video source file and copy it over to the output (only applies to videos).')
    parser.add_argument(
        '--ffmpeg-config', default={"codec": "libx264"}, type=json.loads,
        help='FFMPEG config arguments for encoding output videos. This argument is expected in JSON notation. For a list of possible options, refer to the ffmpeg-imageio docs. Default: \'{"codec": "libx264"}\'.'
    )  # See https://imageio.readthedocs.io/en/stable/format_ffmpeg.html#parameters-for-saving
    parser.add_argument(
        '--backend', default='auto', choices=['auto', 'onnxrt', 'opencv'],
        help='Backend for ONNX model execution. Default: "auto" (prefer onnxrt if available).')
    parser.add_argument(
        '--execution-provider', '--ep', default=None, metavar='EP',
        help='Override onnxrt execution provider (see https://onnxruntime.ai/docs/execution-providers/). If not specified, the presumably fastest available one will be automatically selected. Only used if backend is onnxrt.')
    parser.add_argument(
        '--version', action='version', version=__version__,
        help='Print version number and exit.')
    parser.add_argument(
        '--keep-metadata', '-m', default=False, action='store_true',
        help='Keep metadata of the original image. Default : False.')
    parser.add_argument('--help', '-h', action='help', help='Show this help message and exit.')

    args = parser.parse_args()

    if len(args.input) == 0:
        parser.print_help()
        print('\nPlease supply at least one input path.')
        exit(1)

    if args.input == ['cam']:  # Shortcut for webcam demo with live preview
        args.input = ['<video0>']
        args.preview = True

    if sys.flags.debug:
        print(str(__version__))

    return args


def main():
    args = parse_cli_args()
    ipaths = []

    # add files in folders
    for path in args.input:
        if os.path.isdir(path):
            for file in os.listdir(path):
                ipaths.append(os.path.join(path,file))
        else:
            # Either a path to a regular file, the special 'cam' shortcut
            # or an invalid path. The latter two cases are handled below.
            ipaths.append(path)


    exemptions = []
    exemption_faces = []
    base_opath = args.output
    replacewith = args.replacewith
    enable_preview = args.preview
    draw_scores = args.draw_scores
    threshold = args.thresh
    ellipse = not args.boxes
    mask_scale = args.mask_scale
    keep_audio = args.keep_audio
    ffmpeg_config = args.ffmpeg_config
    backend = args.backend
    in_shape = args.scale
    execution_provider = args.execution_provider
    mosaicsize = args.mosaicsize
    keep_metadata = args.keep_metadata
    replaceimg = None
    disable_progress_output = args.disable_progress_output
    skips = args.skips
    drifts = args.drifts

    if in_shape is not None:
        w, h = in_shape.split('x')
        in_shape = int(w), int(h)
    if replacewith == "img":
        replaceimg = imageio.imread(args.replaceimg)
        print(f'After opening {args.replaceimg} shape: {replaceimg.shape}')
    if args.exemptions is not None:
        centerface = CenterFace(in_shape=None, backend='auto')
        if os.path.exists(args.exemptions):
            if os.path.isdir(args.exemptions):
                for root, folders, files in os.walk(args.exemptions):
                    for name in files:
                        path = os.path.join(root, name)
                        exemptions.append(imageio.imread(args.exemptions))
            else:
                exemptions.append(imageio.imread(args.exemptions))
        for i, exemption in enumerate(exemptions):
            dets, _ = centerface(exemption, threshold=threshold)
            for j, det in enumerate(dets):
                boxes, score = det[:4], det[4]
                x1, y1, x2, y2 = boxes.astype(int)
                x1, y1, x2, y2 = scale_bb(x1, y1, x2, y2, mask_scale)
                # Clip bb coordinates to valid frame region
                y1, y2 = max(0, y1), min(exemption.shape[0] - 1, y2)
                x1, x2 = max(0, x1), min(exemption.shape[1] - 1, x2)
                #"""
                ex1, ey1, ex2, ey2 = scale_bb(x1, y1, x2, y2, 2.0)
                ey1, ey2 = max(0, ey1), min(exemption.shape[0] - 1, ey2)
                ex1, ex2 = max(0, ex1), min(exemption.shape[1] - 1, ex2)
                eframe = exemption[ey1:ey2, ex1:ex2]
                #"""
                #eframe = exemption[y1:y2, x1:x2]
                exemption_face = os.path.join(os.getcwd(), os.path.basename(sys.argv[0])+"."+str(i)+"."+str(j)+".png")
                if sys.flags.debug:
                    print(exemption_face)
                if not os.path.exists(exemption_face):
                    imageio.imsave(exemption_face, eframe)
                exemption_faces.append(exemption_face)
        exemption_length = len(exemption_faces)
        while True:
            path = os.path.join(os.getcwd(), os.path.basename(sys.argv[0])+"."+str(exemption_length)+".png")
            if not os.path.exists(path):
                break
            exemption_length += 1
            exemption_faces.append(path)
        if sys.flags.debug:
            print(str(len(exemption_faces)))
        exemptions = []


    # TODO: scalar downscaling setting (-> in_shape), preserving aspect ratio
    centerface = CenterFace(in_shape=in_shape, backend=backend, override_execution_provider=execution_provider)

    multi_file = len(ipaths) > 1
    if multi_file:
        ipaths = tqdm.tqdm(ipaths, position=0, dynamic_ncols=True, desc='Batch progress')

    for ipath in ipaths:
        opath = base_opath
        if ipath == 'cam':
            ipath = '<video0>'
            enable_preview = True
        filetype = get_file_type(ipath)
        is_cam = filetype == 'cam'
        if opath is None and not is_cam:
            root, ext = os.path.splitext(ipath)
            opath = f'{root}_anonymized{ext}'
        print(f'Input:  {ipath}\nOutput: {opath}')
        if opath is None and not enable_preview:
            print('No output file is specified and the preview GUI is disabled. No output will be produced.')
        if filetype == 'video' or is_cam:
            video_detect(
                ipath=ipath,
                opath=opath,
                centerface=centerface,
                threshold=threshold,
                cam=is_cam,
                replacewith=replacewith,
                mask_scale=mask_scale,
                ellipse=ellipse,
                draw_scores=draw_scores,
                enable_preview=enable_preview,
                nested=multi_file,
                keep_audio=keep_audio,
                ffmpeg_config=ffmpeg_config,
                exemptions=exemption_faces,
                replaceimg=replaceimg,
                mosaicsize=mosaicsize,
                disable_progress_output=disable_progress_output,
                skips=skips,
                drifts=drifts
            )
        elif filetype == 'image':
            image_detect(
                ipath=ipath,
                opath=opath,
                centerface=centerface,
                threshold=threshold,
                replacewith=replacewith,
                mask_scale=mask_scale,
                ellipse=ellipse,
                draw_scores=draw_scores,
                enable_preview=enable_preview,
                keep_metadata=keep_metadata,
                exemptions=exemption_faces,
                replaceimg=replaceimg,
                mosaicsize=mosaicsize
            )
        elif filetype is None:
            print(f'Can\'t determine file type of file {ipath}. Skipping...')
        elif filetype == 'notfound':
            print(f'File {ipath} not found. Skipping...')
        else:
            print(f'File {ipath} has an unknown type {filetype}. Skipping...')


    if exemption_length > 0 and not sys.flags.debug:
        for exemption_face in exemption_faces:
            os.remove(exemption_face)
        while True:
            path = os.path.join(os.getcwd(), os.path.basename(sys.argv[0])+"."+str(exemption_length)+".png")
            if not os.path.exists(path):
                break
            exemption_length += 1
            os.remove(path)
        path = os.path.join(os.getcwd(), os.path.basename(sys.argv[0])+".png")
        if os.path.exists(path):
            os.remove(path)


if __name__ == '__main__':
    main()
